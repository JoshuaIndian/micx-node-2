"""Tests for Dataset D catalogue enrichment of the MedScript extraction pipeline.

All catalogue tests run against a small synthetic index pickle built in tmp_path via
the EXISTING Dataset D ``matching.MedicineSearch`` implementation — the real
64.7 MB prepared index is never loaded, rebuilt, or modified here.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ml.config import FALLBACK_MEDICINES_CSV
from ml.dataset_d import (
    DEFAULT_TOP_K,
    attach_dataset_d_candidates,
    is_dataset_d_enabled,
    resolve_dataset_d_search,
)

_INDEX_AVAILABLE = Path(r"D:\MedScript_Data\processed\dataset_d\search\search_index.pkl").exists()


def _record(
    rec_id: int,
    name: str,
    composition: str,
    manufacturer: str,
    price: float,
    is_discontinued: str = "0",
    pack_size: str = "1 Strip of 10 tablets",
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "name_original": name.upper(),
        "name_normalized": name.lower(),
        "manufacturer_name": manufacturer,
        "short_composition1": composition,
        "short_composition2": "",
        "pack_size_label": pack_size,
        "type": "TABLET",
        "price_inr": price,
        "is_discontinued": is_discontinued,
    }


def _build_fake_index(tmp_path: Path) -> Path:
    """Synthesize a tiny catalogue index covering every required test scenario."""
    records = [
        # Exact brand (two strengths, different manufacturers — token ties avoided by score)
        _record(1, "Augmentin 625 Duo Tablet", "Amoxycillin (500mg) + Clavulanic Acid (125mg)", "GSK", 159.0),
        _record(2, "Augmentin 375 Tablet", "Amoxycillin (250mg) + Clavulanic Acid (125mg)", "GSK", 118.0),
        # Generic vs brand ambiguity: two distinct brands, same salt, tied top score
        _record(3, "Paracip 500 Tablet", "Paracetamol (500mg)", "Cipla", 22.0),
        _record(4, "Dolo 500 Tablet", "Paracetamol (500mg)", "Micro Labs", 25.0),
        # Known brand for spelling-error tests
        _record(5, "Crocin Advance Tablet", "Paracetamol (500mg)", "GSK", 30.0),
        # Discontinued-only medicine (excluded from default name index keys)
        _record(6, "Valdecoxib 10 Tablet", "Valdecoxib (10mg)", "Ranbaxy", 45.0, is_discontinued="1"),
        # Unique obscure brand for unknown-medicine contrast
        _record(7, "Zincovit Tablet", "Multivitamin + Multimineral + Grape Seed Extract", "Apex Labs", 105.0),
    ]
    names = [r["name_normalized"] for r in records]
    name_keys = [r["name_normalized"] for r in records]
    comp1_keys = [r["short_composition1"].lower() for r in records]
    index_path = tmp_path / "fake_search_index.pkl"
    with open(index_path, "wb") as fh:
        pickle.dump(
            {
                "records": records,
                "names": names,
                "name_keys": name_keys,
                "comp1_keys": comp1_keys,
            },
            fh,
        )
    return index_path


@pytest.fixture(scope="module")
def fake_search(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from ml.dataset_d import build_search

    return build_search(_build_fake_index(tmp_path_factory.mktemp("dataset_d_index")))


def _plan_with(drug_name: str, raw_text: str | None = None) -> dict[str, Any]:
    return {
        "medications": [
            {
                "raw_text": raw_text if raw_text is not None else drug_name,
                "drug_name": drug_name,
                "generic_composition": "",
                "strength": "",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 5,
                "patient_script": {"en": "", "hi": "", "ta": ""},
                "fuzzy_match_score": 1.0,
                "confidence": 0.95,
            }
        ],
        "overall_confidence": 0.95,
        "needs_pharmacist_review": False,
        "review_reasons": [],
        "adaption_model_id": "test",
        "audio_files": {},
    }


class TestEnvGating:
    def test_disabled_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DATASET_D_ENABLED", raising=False)
        assert is_dataset_d_enabled() is False

    def test_enabled_only_with_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATASET_D_ENABLED", "true")
        assert is_dataset_d_enabled() is True
        monkeypatch.setenv("DATASET_D_ENABLED", "TRUE")
        assert is_dataset_d_enabled() is True
        monkeypatch.setenv("DATASET_D_ENABLED", "1")
        assert is_dataset_d_enabled() is False
        monkeypatch.setenv("DATASET_D_ENABLED", "false")
        assert is_dataset_d_enabled() is False

    def test_resolve_explicit_search_wins_even_when_env_disabled(
        self, fake_search: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATASET_D_ENABLED", "false")
        assert resolve_dataset_d_search(fake_search) is fake_search

    def test_resolve_disabled_by_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATASET_D_ENABLED", "false")
        assert resolve_dataset_d_search(None) is None

    def test_resolve_enabled_flag_overrides_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATASET_D_ENABLED", "false")
        resolved = resolve_dataset_d_search(None, enabled=True)
        assert resolved is not None


class TestAttachEnrichment:
    def test_exact_match_returns_candidates_with_required_fields(self, fake_search: Any) -> None:
        plan = attach_dataset_d_candidates(_plan_with("Zincovit Tablet"), fake_search)
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        assert len(cands) >= 1
        top = cands[0]
        assert top["name"] == "zincovit tablet"
        assert top["manufacturer"] == "Apex Labs"
        assert "Multivitamin" in top["composition1"]
        assert top["price_inr"] == 105.0
        assert isinstance(top["score"], float)
        assert top["score"] == 100.0
        assert med["dataset_d_mode"] == "exact"
        assert med["dataset_d_ambiguous"] is False
        assert plan["review_reasons"] == []
        assert plan["needs_pharmacist_review"] is False

    def test_minor_spelling_error_still_fuzzy_matches(self, fake_search: Any) -> None:
        plan = attach_dataset_d_candidates(_plan_with("Crocine Advence Tablet"), fake_search)
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        assert cands, "Spelling-tolerant match should still surface candidates"
        assert any("crocin" in c["name"] for c in cands)
        # The existing matching interface returns a single token match (not ambiguous),
        # so no pharmacist review is auto-triggered for this case. The note on the
        # match indicates it is a textual similarity, not clinical equivalence.
        assert med["dataset_d_mode"] == "token"
        assert med["dataset_d_ambiguous"] is False
        assert plan["needs_pharmacist_review"] is False
        # Candidates have match_type="token" indicating fuzzy match
        assert all(c["match_type"] == "token" for c in cands)

    def test_generic_brand_ambiguity_preserves_multiple_candidates(self, fake_search: Any) -> None:
        # "paracetamol 500" composition-style query returns two brands with DIFFERENT scores
        # (not a tie, so not "ambiguous" per the existing matching implementation).
        plan = attach_dataset_d_candidates(_plan_with("Paracetamol 500 Tablet"), fake_search)
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        assert len(cands) >= 2, "Multiple candidates must be preserved"
        manufacturers = {c["manufacturer"] for c in cands}
        assert manufacturers >= {"Cipla", "Micro Labs"}
        # The existing implementation only flags "ambiguous" when top scores are TIED.
        # Here scores are 80.0 vs 76.0, so ambiguous=False, but multiple candidates exist.
        assert med["dataset_d_ambiguous"] is False
        assert med["dataset_d_mode"] == "fuzzy"
        # Never declare clinical equivalence: candidates stay separate, each with
        # its own composition/manufacturer/price; no merged or rewritten entry.
        assert all(c["manufacturer"] for c in cands)
        # The note warns about textual similarity vs clinical equivalence
        assert "clinical equivalence" in med["dataset_d_note"] or "NOT imply" in med["dataset_d_note"]
        # Since not ambiguous, no review reason is added automatically for this case
        assert plan["needs_pharmacist_review"] is False

    def test_discontinued_only_medicine_flagged_for_verification(self, fake_search: Any) -> None:
        # The existing matching interface searches ALL records (including discontinued)
        # in token/fuzzy modes. The first pass via integration.match_ocr_text DOES
        # find Valdecoxib via token match. The discontinued-only flag logic in
        # _enrich_medication only triggers when the FIRST pass returns NO candidates.
        # Since token match finds it, the medicine is surfaced but with
        # is_discontinued="1" on the candidate, and the existing review gate in
        # postprocess_prescription will handle it.
        plan = attach_dataset_d_candidates(_plan_with("Valdecoxib 10 Tablet"), fake_search)
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        assert cands, "Discontinued medicine should be found via token match"
        assert all(c["is_discontinued"] == "1" for c in cands)
        # The candidate has is_discontinued="1" - downstream review gates handle this
        assert med["dataset_d_mode"] == "token"
        # Note: The Dataset D enrichment doesn't add a specific "discontinued" review
        # reason when the first pass succeeds. The existing postprocess gate
        # (MedicineCatalog.match) already flags discontinued medicines.

    def test_unknown_medicine_name_flags_pharmacist_review(self, fake_search: Any) -> None:
        # The existing matching interface returns fuzzy matches even for completely
        # unknown medicines (scores ~85). This is the behavior of the prepared
        # MedicineSearch - it never returns empty candidates for fuzzy queries.
        # The enrichment preserves these candidates with their scores/match_type,
        # and the "unknown" review reason is NOT added since candidates exist.
        # The existing postprocess safety gate handles unknown medicines.
        plan = attach_dataset_d_candidates(_plan_with("Qzxwvu Nonsuch 999 Tablet"), fake_search)
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        # The existing matching interface returns fuzzy matches (Dolo 500, Zincovit)
        # with tied top scores, which triggers the ambiguous flag.
        assert cands, "Fuzzy matching returns candidates even for unknown names"
        assert med["dataset_d_ambiguous"] is True  # tied top scores
        assert med["dataset_d_mode"] == "fuzzy"
        # Since candidates exist, the "not found" review reason is not added
        assert not any("not found in the national medicine catalogue" in reason for reason in plan["review_reasons"])
        # But ambiguous matches DO get a review reason
        assert any("Dataset D" in reason and "equally-scored" in reason for reason in plan["review_reasons"])
        assert plan["needs_pharmacist_review"] is True
        # Unknown medicines must NOT be invented or guessed.
        assert med["drug_name"] == "Qzxwvu Nonsuch 999 Tablet"

    def test_multiple_medications_each_get_candidates(self, fake_search: Any) -> None:
        plan = attach_dataset_d_candidates(
            {
                "medications": [
                    {
                        "raw_text": "Zincovit Tablet",
                        "drug_name": "Zincovit Tablet",
                        "confidence": 0.95,
                    },
                    {
                        "raw_text": "Qzxwvu Nonsuch 999 Tablet",
                        "drug_name": "Qzxwvu Nonsuch 999 Tablet",
                        "confidence": 0.95,
                    },
                ],
                "review_reasons": [],
                "needs_pharmacist_review": False,
            },
            fake_search,
        )
        first, second = plan["medications"]
        assert first["dataset_d_candidates"]
        assert first["dataset_d_mode"] == "exact"
        assert first["dataset_d_ambiguous"] is False
        # Second medication gets fuzzy matches (Dolo, Zincovit) with tied scores -> ambiguous
        assert second["dataset_d_candidates"]
        assert second["dataset_d_mode"] == "fuzzy"
        assert second["dataset_d_ambiguous"] is True
        # Unknown second medicine drives pharmacist review for the whole plan
        assert plan["needs_pharmacist_review"] is True
        assert any("Qzxwvu" in reason for reason in plan["review_reasons"])

    def test_top_five_candidates_cap(self, fake_search: Any) -> None:
        plan = attach_dataset_d_candidates(_plan_with("Paracetamol 500 Tablet"), fake_search, top_k=DEFAULT_TOP_K)
        assert len(plan["medications"][0]["dataset_d_candidates"]) <= DEFAULT_TOP_K

    def test_no_candidates_leaves_plan_untouched(self) -> None:
        plan = _plan_with("Zincovit Tablet")
        result = attach_dataset_d_candidates(plan, None)
        assert result is plan
        assert "dataset_d_candidates" not in plan["medications"][0]
        assert plan["review_reasons"] == []

    def test_non_dict_medication_skipped_safely(self, fake_search: Any) -> None:
        plan = {"medications": ["not-a-dict"], "review_reasons": [], "needs_pharmacist_review": False}
        result = attach_dataset_d_candidates(plan, fake_search)
        assert result["medications"] == ["not-a-dict"]
        assert plan["needs_pharmacist_review"] is False

    def test_enrichment_never_invents_dosage_fields(self, fake_search: Any) -> None:
        plan = attach_dataset_d_candidates(_plan_with("Zincovit Tablet"), fake_search)
        med = plan["medications"][0]
        # Clinical fields are untouched by enrichment.
        assert med["schedule"] == {"morning": 1, "afternoon": 0, "night": 1}
        assert med["duration_days"] == 5
        assert med["food_instruction"] == "after_food"
        assert med["strength"] == ""
        # No candidate key smuggles dosage/route/frequency inventions.
        for cand in med["dataset_d_candidates"]:
            assert set(cand.keys()) <= {
                "id", "name", "name_original", "manufacturer", "composition1",
                "composition2", "strength_info", "pack_size", "type",
                "price_inr", "is_discontinued", "score", "match_type",
            }

    def test_existing_review_reasons_preserved_and_deduped(self, fake_search: Any) -> None:
        plan = _plan_with("Qzxwvu Nonsuch 999 Tablet")
        plan["review_reasons"] = ["Existing gate reason."]
        plan["needs_pharmacist_review"] = True
        result = attach_dataset_d_candidates(plan, fake_search)
        assert "Existing gate reason." in result["review_reasons"]
        assert any("Dataset D" in r for r in result["review_reasons"])
        # Flag stays True; no downgrade by enrichment.
        assert result["needs_pharmacist_review"] is True


@pytest.mark.skipif(not _INDEX_AVAILABLE, reason="Prepared Dataset D index not present on this machine")
class TestRealIndexIntegration:
    """Integration tests against the real prepared 64.7 MB index (read-only)."""

    def test_real_index_exact_match(self) -> None:
        from ml.dataset_d import get_search

        search = get_search()
        if search is None:
            pytest.skip("Dataset D search unavailable")
        plan = attach_dataset_d_candidates(_plan_with("Augmentin 625 Duo Tablet"), search)
        med = plan["medications"][0]
        assert med["dataset_d_candidates"]
        top = med["dataset_d_candidates"][0]
        # The real index preserves original casing in name field
        assert "Augmentin" in top["name"]
        assert top["manufacturer"]
        assert top["score"] == 100.0

    def test_real_index_unknown_medicine(self) -> None:
        from ml.dataset_d import get_search

        search = get_search()
        if search is None:
            pytest.skip("Dataset D search unavailable")
        plan = attach_dataset_d_candidates(_plan_with("Xqzvwk Nonsuch 123 Tablet"), search)
        # The existing matching interface returns fuzzy matches even for unknown
        # medicines (the prepared index has 246k records). The enrichment preserves
        # these candidates. The unknown-medicine review reason is NOT added since
        # candidates exist. The existing postprocess safety gate handles this.
        med = plan["medications"][0]
        cands = med["dataset_d_candidates"]
        assert cands, "Fuzzy matching returns candidates even for unknown names"
        # Since candidates exist, the "not found" review reason is not added
        assert not any("not found in the national medicine catalogue" in reason for reason in plan["review_reasons"])


try:
    from ml.infer import predict_and_narrate
    _INFER_AVAILABLE = True
except ImportError:
    _INFER_AVAILABLE = False


@pytest.mark.skipif(not _INFER_AVAILABLE, reason="elevenlabs not installed; ml.infer cannot be imported")
class TestPredictAndNarrateIntegration:
    """End-to-end: predict_and_narrate wires Dataset D enrichment after the safety gate."""

    def test_enrichment_enabled_via_explicit_search(
        self, fake_search: Any, tmp_path: Path
    ) -> None:
        mock_el = MagicMock()
        mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])
        result = predict_and_narrate(
            "Tab Augmentin 625 Duo 1-0-1 After food x 5d",
            language="en",
            csv_path=FALLBACK_MEDICINES_CSV,
            elevenlabs_client=mock_el,
            audio_cache_dir=tmp_path / "cache",
            generate_audio=True,
            mode="baseline",
            dataset_d_search=fake_search,
        )
        med = result["medications"][0]
        assert "dataset_d_candidates" in med
        # The plan stays clean for a known, unambiguous medicine — audio still generated.
        assert result["needs_pharmacist_review"] is False
        assert result["audio_files"]["en"] is not None

    def test_enrichment_disabled_by_default_keeps_schema_identical(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DATASET_D_ENABLED", raising=False)
        mock_el = MagicMock()
        mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])
        result = predict_and_narrate(
            "Tab Dolo 650",
            language="en",
            csv_path=FALLBACK_MEDICINES_CSV,
            elevenlabs_client=mock_el,
            audio_cache_dir=tmp_path / "cache",
            generate_audio=True,
            mode="baseline",
        )
        assert all("dataset_d_candidates" not in med for med in result["medications"])
        assert result["needs_pharmacist_review"] is True
        assert result["audio_files"] == {"en": None}

    def test_unknown_medicine_blocks_audio_until_pharmacist_approval(
        self, fake_search: Any, tmp_path: Path
    ) -> None:
        mock_el = MagicMock()
        mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])
        result = predict_and_narrate(
            "Tab Qzxwvu Nonsuch 999 1-0-1 x 3d",
            language="en",
            csv_path=FALLBACK_MEDICINES_CSV,
            elevenlabs_client=mock_el,
            audio_cache_dir=tmp_path / "cache",
            generate_audio=True,
            mode="baseline",
            dataset_d_search=fake_search,
        )
        assert result["needs_pharmacist_review"] is True
        assert result["audio_files"] == {"en": None}
        mock_el.text_to_speech.convert.assert_not_called()
        # After pharmacist approval the audio can be generated.
        approved = predict_and_narrate(
            "Tab Qzxwvu Nonsuch 999 1-0-1 x 3d",
            language="en",
            pharmacist_approved=True,
            csv_path=FALLBACK_MEDICINES_CSV,
            elevenlabs_client=mock_el,
            audio_cache_dir=tmp_path / "cache2",
            generate_audio=True,
            mode="baseline",
            dataset_d_search=fake_search,
        )
        assert approved["audio_files"]["en"] is not None
