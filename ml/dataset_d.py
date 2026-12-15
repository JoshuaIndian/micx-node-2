"""Dataset D national-catalogue matching, connected to the MedScript extraction stage.

Read-only consumer of the PREPARED Dataset D RapidFuzz index
(``D:\\MedScript_Data\\processed\\dataset_d\\search\\search_index.pkl``). This module
never rebuilds, redownloads, or modifies the catalogue or index — it only loads the
existing pickle through the existing ``matching.MedicineSearch`` implementation and
passes extracted medicine names through the existing integration interface
(``integration.match_ocr_text``).

Design constraints (per Dataset D integration spec):
  - Pass extracted medicine names to the EXISTING matching interface (no new matcher).
  - Return the top five candidates with medicine name, composition, manufacturer,
    price and matching score (fields come verbatim from the catalogue record).
  - Preserve multiple candidates when ambiguous; never declare clinical equivalence.
  - Never invent strengths, dosages, routes, frequencies or durations — enrichment
    only ADDS catalogue candidate information and pharmacist-review reasons.
  - Send uncertain matches (ambiguous / unknown / discontinued-only) to pharmacist
    verification via the existing ``review_reasons`` safety gate.
  - Opt-in, mirroring the IAM OCR precedent: disabled unless ``DATASET_D_ENABLED=true``
    or an explicit ``search`` instance / ``dataset_d_enabled=True`` is passed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

# Prepared Dataset D deliverables (read-only; never written to by MedScript).
DATASET_D_SEARCH_DIR = Path(r"D:\MedScript_Data\processed\dataset_d\search")
DATASET_D_INDEX_PATH = DATASET_D_SEARCH_DIR / "search_index.pkl"
DATASET_D_ENABLED_ENV = "DATASET_D_ENABLED"
DEFAULT_TOP_K = 5

# Keys passed through verbatim from the existing matching implementation's
# candidate dicts. Enrichment adds no fields of its own and never fabricates
# dosage/strength/route/frequency/duration information.
_CANDIDATE_PASSTHROUGH_KEYS = (
    "id",
    "name",
    "name_original",
    "manufacturer",
    "composition1",
    "composition2",
    "strength_info",
    "pack_size",
    "type",
    "price_inr",
    "is_discontinued",
    "score",
    "match_type",
)

_SEARCH_MODULE: Any = None
_INTEGRATION_MODULE: Any = None
_SEARCH_INSTANCE: Any = None


def is_dataset_d_enabled(env_value: str | None = None) -> bool:
    """Return True only when DATASET_D_ENABLED is explicitly "true" (default: off)."""
    raw = os.getenv(DATASET_D_ENABLED_ENV, "false") if env_value is None else env_value
    return str(raw).strip().lower() == "true"


def is_dataset_d_index_available() -> bool:
    """True when the prepared search index exists on disk (read-only check)."""
    return DATASET_D_INDEX_PATH.exists()


def _load_search_module() -> Any:
    """Import the existing Dataset D ``matching.py`` by explicit file path (no rebuild)."""
    global _SEARCH_MODULE
    if _SEARCH_MODULE is not None:
        return _SEARCH_MODULE
    module_path = DATASET_D_SEARCH_DIR / "matching.py"
    if not module_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("matching", module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules["matching"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("matching", None)
        return None
    _SEARCH_MODULE = module
    return _SEARCH_MODULE


def _load_integration_module() -> Any:
    """Import the existing Dataset D ``integration.py`` (the existing matching interface)."""
    global _INTEGRATION_MODULE
    if _INTEGRATION_MODULE is not None:
        return _INTEGRATION_MODULE
    module_path = DATASET_D_SEARCH_DIR / "integration.py"
    if not module_path.exists():
        return None
    # Ensure sys.modules["matching"] resolves to the prepared implementation before
    # integration.py's own ``import matching`` runs.
    _load_search_module()
    spec = importlib.util.spec_from_file_location("dataset_d_integration", module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules["dataset_d_integration"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("dataset_d_integration", None)
        return None
    _INTEGRATION_MODULE = module
    return _INTEGRATION_MODULE


def build_search(index_path: str | Path | None = None) -> Any:
    """Construct the existing MedicineSearch against a prepared index (default: real one).

    Exposes the prepared implementation without modifying it; used by tests with a
    small temporary index and by production with the real 64.7 MB pickle.
    """
    module = _load_search_module()
    if module is None:
        return None
    return module.load_search(str(index_path) if index_path is not None else None)


def get_search() -> Any:
    """Lazily load (and cache) MedicineSearch over the prepared real index.

    Returns None when the index or its implementation is unavailable, so callers
    degrade gracefully without touching the pharmacist safety gate.
    """
    global _SEARCH_INSTANCE
    if _SEARCH_INSTANCE is not None:
        return _SEARCH_INSTANCE
    if not is_dataset_d_index_available():
        return None
    try:
        _SEARCH_INSTANCE = build_search(DATASET_D_INDEX_PATH)
    except Exception:
        _SEARCH_INSTANCE = None
    return _SEARCH_INSTANCE


def resolve_dataset_d_search(
    search: Any | None = None,
    enabled: bool | None = None,
) -> Any:
    """Resolve which search instance (if any) enrichment should use.

    - Explicit ``search`` wins (used by tests and direct callers).
    - ``enabled=False`` disables; ``enabled=True`` loads the real prepared index.
    - ``enabled=None`` defers to the DATASET_D_ENABLED environment variable
      (default "false", mirroring the IAM OCR opt-in precedent).
    """
    if search is not None:
        return search
    if enabled is None:
        enabled = is_dataset_d_enabled()
    if not enabled:
        return None
    return get_search()


def _match_via_existing_interface(
    query: str,
    search: Any,
    top_k: int,
) -> dict[str, Any] | None:
    """Pass one extracted medicine name through the EXISTING integration interface."""
    integration = _load_integration_module()
    if integration is None:
        return None
    try:
        return integration.match_ocr_text(query, search=search, mode="auto", top_k=top_k)
    except Exception:
        return None


def _discontinued_pass(query: str, search: Any, top_k: int) -> dict[str, Any] | None:
    """Second pass through the EXISTING MedicineSearch including discontinued entries.

    Only used when the normal interface returned nothing, so a prescribed medicine
    that exists solely as a discontinued catalogue entry is surfaced for pharmacist
    verification instead of silently vanishing. Read-only use of search().
    """
    cleaned = str(query or "").strip()
    if not cleaned:
        return None
    try:
        return search.search(cleaned, mode="auto", top_k=top_k, include_discontinued=True)
    except Exception:
        return None


def _clean_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project catalogue candidates onto the stable passthrough contract.

    Values are copied verbatim from the existing matching implementation; nothing
    is derived, defaulted, or invented here.
    """
    out: list[dict[str, Any]] = []
    for cand in candidates or []:
        if not isinstance(cand, dict):
            continue
        entry = {key: cand.get(key) for key in _CANDIDATE_PASSTHROUGH_KEYS}
        out.append(entry)
    return out


def _enrich_medication(med: dict[str, Any], search: Any, top_k: int) -> dict[str, Any]:
    """Attach Dataset D candidates and uncertainty flags to one normalized medication."""
    drug_name = str(med.get("drug_name") or "").strip()
    raw_text = str(med.get("raw_text") or "").strip()
    query = drug_name or raw_text

    result = _match_via_existing_interface(query, search, top_k) if query else None
    candidates = list(result.get("candidates") or []) if result else []

    # Fallback query: the raw extracted line (may retain form prefixes the fuzzy
    # scorers tolerate).
    if not candidates and raw_text and raw_text != query:
        raw_result = _match_via_existing_interface(raw_text, search, top_k)
        if raw_result and raw_result.get("candidates"):
            result, candidates = raw_result, list(raw_result["candidates"])

    # Discontinued pass: the existing interface excludes discontinued entries; when
    # nothing else matched, surface discontinued-only hits for pharmacist review.
    discontinued_only = False
    if not candidates and query:
        disc_result = _discontinued_pass(query, search, top_k)
        if disc_result and disc_result.get("candidates"):
            result, candidates = disc_result, list(disc_result["candidates"])
            discontinued_only = True

    med["dataset_d_candidates"] = _clean_candidates(candidates)[:top_k]
    med["dataset_d_ambiguous"] = bool(result.get("ambiguous")) if result else False
    med["dataset_d_mode"] = str(result.get("mode_used") or "none") if result else "none"
    med["dataset_d_note"] = str(result.get("note") or "") if result else ""

    reasons: list[str] = []
    label = drug_name or raw_text or "Unknown Medication"
    if med["dataset_d_ambiguous"]:
        reasons.append(
            f"Dataset D: '{label}' has multiple equally-scored candidates — pharmacist "
            f"selection required. Match scores are textual similarity only and do NOT "
            f"imply clinical equivalence."
        )
    if discontinued_only:
        reasons.append(
            f"Dataset D: '{label}' matched only discontinued medicine entries in the "
            f"national catalogue — pharmacist verification required."
        )
    if not med["dataset_d_candidates"]:
        reasons.append(
            f"Dataset D: '{label}' not found in the national medicine catalogue — "
            f"unknown medicine name; pharmacist verification required."
        )
    return {"reasons": reasons, "matched": bool(med["dataset_d_candidates"])}


def attach_dataset_d_candidates(
    plan: dict[str, Any],
    search: Any | None = None,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Enrich a postprocessed prescription plan with Dataset D catalogue candidates.

    Called by ``predict_and_narrate`` after the existing extraction + RapidFuzz
    safety-gate stage. When ``search`` is None the plan is returned untouched, so
    default (disabled) behavior is byte-for-byte unchanged.

    Enrichment only ADDS per-medication ``dataset_d_*`` fields and appends
    pharmacist-review reasons for uncertain matches (ambiguous, unknown, or
    discontinued-only). It never modifies extracted strengths, schedules,
    durations, or any other clinical field, and never merges or replaces
    candidates.
    """
    if search is None:
        return plan
    medications = plan.get("medications")
    if not isinstance(medications, list):
        return plan

    new_reasons: list[str] = []
    for med in medications:
        if not isinstance(med, dict):
            continue
        outcome = _enrich_medication(med, search, top_k)
        new_reasons.extend(outcome["reasons"])

    if new_reasons:
        existing = plan.get("review_reasons")
        merged = list(existing) if isinstance(existing, list) else []
        merged.extend(r for r in new_reasons if r not in merged)
        plan["review_reasons"] = list(dict.fromkeys(merged))
        plan["needs_pharmacist_review"] = True
    return plan
