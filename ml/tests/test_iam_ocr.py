"""Tests for IAM OCR provider — mocked model loading, image validation, error handling.

These tests do NOT load the actual 9B model (forbidden on this CPU-only machine).
They verify:
- Configuration resolution and validation logic (no model load)
- Image preprocessing and validation
- Error handling for invalid inputs
- Lazy loading behavior
- Chat template message construction
- Integration surface: IAM OCR as ocr_fn feeding the existing pipeline
- Real adapter directory static checks (file presence, config contents)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

from ml.iam_ocr import (
    DEFAULT_ADAPTER_DIR,
    IAMOCRConfig,
    IAMOCRPredictor,
    create_iam_ocr_fn,
    create_iam_ocr_predictor,
    is_iam_ocr_available,
    transcribe_handwritten_line,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_rgb_image() -> Image.Image:
    """Create a small RGB test image."""
    return Image.new("RGB", (128, 32), color="white")


@pytest.fixture
def tiny_png_bytes(tiny_rgb_image: Image.Image) -> bytes:
    buf = io.BytesIO()
    tiny_rgb_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def adapter_dir(tmp_path: Path) -> Path:
    """A fake adapter directory with the files validate() requires."""
    d = tmp_path / "adaption_export"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"stub")
    (d / "processor_config.json").write_text("{}", encoding="utf-8")
    return d


def _make_loaded_predictor() -> IAMOCRPredictor:
    """Predictor with mocked loaded model/processor (no real model)."""
    p = IAMOCRPredictor()
    p._loaded = True
    p._model = MagicMock()
    p._processor = MagicMock()
    return p


def _setup_mock_pipeline(predictor: IAMOCRPredictor, decoded: str) -> None:
    """Configure mocked processor + generate chain for a full predict() pass."""
    fake_input_ids = MagicMock()
    fake_input_ids.shape = [1, 10]
    fake_inputs = {"input_ids": fake_input_ids, "pixel_values": MagicMock()}

    predictor._processor.apply_chat_template.return_value = fake_inputs
    predictor._processor.tokenizer.pad_token_id = 0
    predictor._processor.tokenizer.eos_token_id = 1
    predictor._processor.tokenizer.decode.return_value = decoded

    fake_param = MagicMock()
    fake_param.device = "cpu"
    predictor._model.parameters.return_value = iter([fake_param])
    predictor._model.generate.return_value = MagicMock()


# ---------------------------------------------------------------------------
# Configuration resolution tests
# ---------------------------------------------------------------------------

class TestIAMOCRConfig:
    def test_default_disabled(self, monkeypatch):
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        cfg = IAMOCRConfig()
        assert cfg.enabled is False

    def test_enabled_via_env(self, monkeypatch):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        cfg = IAMOCRConfig()
        assert cfg.enabled is True

    def test_enabled_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("IAM_OCR_ENABLED", "TRUE")
        cfg = IAMOCRConfig()
        assert cfg.enabled is True

    def test_adapter_dir_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(tmp_path))
        cfg = IAMOCRConfig()
        assert cfg.adapter_dir == tmp_path

    def test_base_model_default(self, monkeypatch):
        monkeypatch.delenv("IAM_BASE_MODEL", raising=False)
        cfg = IAMOCRConfig()
        assert cfg.base_model == "togethercomputer/Qwen3.5-9B"

    def test_max_new_tokens_default(self, monkeypatch):
        monkeypatch.delenv("IAM_MAX_NEW_TOKENS", raising=False)
        cfg = IAMOCRConfig()
        assert cfg.max_new_tokens == 128


# ---------------------------------------------------------------------------
# Device/dtype resolution tests
# ---------------------------------------------------------------------------

class TestDeviceResolution:
    def test_device_auto_resolves(self, monkeypatch):
        monkeypatch.setenv("IAM_DEVICE", "auto")
        cfg = IAMOCRConfig()
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert cfg.get_device() == expected

    def test_device_explicit_cuda(self, monkeypatch):
        monkeypatch.setenv("IAM_DEVICE", "cuda")
        cfg = IAMOCRConfig()
        assert cfg.get_device() == "cuda"

    def test_dtype_explicit(self, monkeypatch):
        monkeypatch.setenv("IAM_DTYPE", "float16")
        cfg = IAMOCRConfig()
        assert cfg.get_torch_dtype() == torch.float16

    def test_dtype_auto_cpu_is_fp32(self, monkeypatch):
        monkeypatch.setenv("IAM_DEVICE", "cpu")
        monkeypatch.setenv("IAM_DTYPE", "auto")
        cfg = IAMOCRConfig()
        assert cfg.get_torch_dtype() == torch.float32

    def test_dtype_auto_cuda_is_bf16(self, monkeypatch):
        monkeypatch.setenv("IAM_DEVICE", "cuda")
        monkeypatch.setenv("IAM_DTYPE", "auto")
        cfg = IAMOCRConfig()
        assert cfg.get_torch_dtype() == torch.bfloat16


# ---------------------------------------------------------------------------
# Validation tests (no model load)
# ---------------------------------------------------------------------------

class TestValidation:
    def test_validate_disabled(self, monkeypatch):
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        cfg = IAMOCRConfig()
        ok, msg = cfg.validate()
        assert ok is False
        assert "disabled" in msg.lower()

    def test_validate_peft_missing(self, monkeypatch, adapter_dir):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(adapter_dir))
        cfg = IAMOCRConfig()
        with patch("ml.iam_ocr._PEFT_AVAILABLE", False):
            ok, msg = cfg.validate()
        assert ok is False
        assert "peft" in msg.lower()

    def test_validate_missing_adapter_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(tmp_path / "nope"))
        with patch("ml.iam_ocr._PEFT_AVAILABLE", True):
            cfg = IAMOCRConfig()
            ok, msg = cfg.validate()
        assert ok is False
        assert "not found" in msg.lower()

    def test_validate_missing_adapter_model(self, monkeypatch, tmp_path):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        d = tmp_path / "partial"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(d))
        with patch("ml.iam_ocr._PEFT_AVAILABLE", True):
            cfg = IAMOCRConfig()
            ok, msg = cfg.validate()
        assert ok is False
        assert "adapter_model.safetensors" in msg

    def test_validate_missing_processor_config(self, monkeypatch, tmp_path):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        d = tmp_path / "partial2"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(b"x")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(d))
        with patch("ml.iam_ocr._PEFT_AVAILABLE", True):
            cfg = IAMOCRConfig()
            ok, msg = cfg.validate()
        assert ok is False
        assert "processor_config.json" in msg

    def test_validate_ok(self, monkeypatch, adapter_dir):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(adapter_dir))
        with patch("ml.iam_ocr._PEFT_AVAILABLE", True):
            cfg = IAMOCRConfig()
            ok, msg = cfg.validate()
        assert ok is True
        assert "valid" in msg.lower()


# ---------------------------------------------------------------------------
# Image handling tests
# ---------------------------------------------------------------------------

class TestImageHandling:
    def test_preprocess_converts_grayscale_to_rgb(self):
        predictor = _make_loaded_predictor()
        gray_img = Image.new("L", (64, 16), color=128)
        result = predictor._preprocess_image(gray_img)
        assert result.mode == "RGB"

    def test_preprocess_converts_rgba_to_rgb(self):
        predictor = _make_loaded_predictor()
        rgba_img = Image.new("RGBA", (64, 16), color=(255, 255, 255, 128))
        result = predictor._preprocess_image(rgba_img)
        assert result.mode == "RGB"

    def test_preprocess_passthrough_rgb(self, tiny_rgb_image):
        predictor = _make_loaded_predictor()
        result = predictor._preprocess_image(tiny_rgb_image)
        assert result is tiny_rgb_image

    def test_predict_rejects_unsupported_type(self):
        predictor = _make_loaded_predictor()
        with pytest.raises(ValueError, match="Unsupported image input type"):
            predictor.predict(12345)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# predict() end-to-end with mocked processor + generate
# ---------------------------------------------------------------------------

class TestPredictMockedGeneration:
    def test_predict_from_bytes(self, tiny_png_bytes):
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, " hello world")
        result = predictor.predict(tiny_png_bytes)
        assert result == "hello world"
        predictor._processor.apply_chat_template.assert_called_once()

    def test_predict_from_pil(self, tiny_rgb_image):
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, " test line")
        result = predictor.predict(tiny_rgb_image)
        assert result == "test line"

    def test_predict_from_path(self, tmp_path, tiny_rgb_image):
        img_path = tmp_path / "line.png"
        tiny_rgb_image.save(img_path)
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, " from path")
        result = predictor.predict(str(img_path))
        assert result == "from path"

    def test_predict_strips_output(self, tiny_rgb_image):
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, "  padded text \n")
        result = predictor.predict(tiny_rgb_image)
        assert result == "padded text"

    def test_generate_called_with_greedy_decoding(self, tiny_rgb_image):
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, " x")
        predictor.predict(tiny_rgb_image)
        _, kwargs = predictor._model.generate.call_args
        assert kwargs["do_sample"] is False
        assert kwargs["max_new_tokens"] == 128

    def test_apply_chat_template_flags(self, tiny_rgb_image):
        predictor = _make_loaded_predictor()
        _setup_mock_pipeline(predictor, " x")
        predictor.predict(tiny_rgb_image)
        _, kwargs = predictor._processor.apply_chat_template.call_args
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["tokenize"] is True
        assert kwargs["return_dict"] is True
        assert kwargs["return_tensors"] == "pt"

    def test_invalid_bytes_raise(self):
        predictor = _make_loaded_predictor()
        with pytest.raises(Exception):
            predictor.predict(b"not-an-image-at-all")


# ---------------------------------------------------------------------------
# Lazy loading tests
# ---------------------------------------------------------------------------

class TestLazyLoading:
    def test_not_loaded_on_init(self):
        predictor = IAMOCRPredictor()
        assert predictor.is_loaded is False
        assert predictor._model is None
        assert predictor._processor is None

    def test_predict_triggers_lazy_load(self, monkeypatch, tiny_rgb_image):
        """predict() on a disabled config fails fast without loading anything."""
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        predictor = IAMOCRPredictor()
        with pytest.raises(RuntimeError, match="disabled"):
            predictor.predict(tiny_rgb_image)
        assert predictor.is_loaded is False
        assert predictor._load_error is not None

    def test_load_error_cached(self):
        predictor = IAMOCRPredictor()
        predictor._load_error = "Previous load failed"
        with pytest.raises(RuntimeError, match="Previous load failed"):
            predictor.load()

    def test_unload_resets_state(self):
        predictor = IAMOCRPredictor()
        predictor._loaded = True
        predictor._model = MagicMock()
        predictor._processor = MagicMock()
        predictor.unload()
        assert predictor.is_loaded is False
        assert predictor._model is None
        assert predictor._processor is None

    def test_disabled_config_never_loads_model(self, monkeypatch):
        """Critical safety property: default config must never attempt a model load."""
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        with patch("ml.iam_ocr.AutoModelForImageTextToText.from_pretrained") as mock_load:
            predictor = IAMOCRPredictor()
            with pytest.raises(RuntimeError):
                predictor.predict("whatever.png")
            mock_load.assert_not_called()


# ---------------------------------------------------------------------------
# Mocked model loading (AutoProcessor / AutoModelForImageTextToText / PeftModel wiring)
# ---------------------------------------------------------------------------

class TestMockedModelLoading:
    def test_load_model_wiring(self, monkeypatch, adapter_dir):
        """Verify _load_model wires AutoProcessor -> AutoModelForImageTextToText -> PeftModel."""
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(adapter_dir))
        monkeypatch.setenv("IAM_DEVICE", "cpu")

        mock_processor = MagicMock()
        mock_base_model = MagicMock()
        mock_peft_model = MagicMock()
        # Module.to() returns self; mock must do the same for the CPU move path
        mock_peft_model.to.return_value = mock_peft_model

        with (
            patch("ml.iam_ocr.AutoProcessor.from_pretrained", return_value=mock_processor) as m_proc,
            patch(
                "ml.iam_ocr.AutoModelForImageTextToText.from_pretrained",
                return_value=mock_base_model,
            ) as m_base,
            # Patch the module attribute (peft may not be installed; PeftModel is None then)
            patch("ml.iam_ocr.PeftModel", MagicMock()) as m_peft_cls,
            patch("ml.iam_ocr._PEFT_AVAILABLE", True),
        ):
            m_peft_cls.from_pretrained.return_value = mock_peft_model
            predictor = IAMOCRPredictor()
            predictor.load()

        assert predictor.is_loaded is True
        # Processor loads from the adapter dir (tokenizer + image processor config live there)
        m_proc.assert_called_once()
        assert m_proc.call_args.args[0] == str(adapter_dir)
        # Base model loads by ID (not from the adapter dir)
        m_base.assert_called_once()
        assert m_base.call_args.args[0] == "togethercomputer/Qwen3.5-9B"
        assert m_base.call_args.kwargs["torch_dtype"] == torch.float32  # cpu -> fp32
        # PEFT wraps the base model with the adapter
        m_peft_cls.from_pretrained.assert_called_once()
        assert m_peft_cls.from_pretrained.call_args.args[0] is mock_base_model
        assert m_peft_cls.from_pretrained.call_args.args[1] == str(adapter_dir)
        assert predictor._model is mock_peft_model
        mock_peft_model.eval.assert_called_once()

    def test_load_model_cuda_uses_device_map(self, monkeypatch, adapter_dir):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(adapter_dir))
        monkeypatch.setenv("IAM_DEVICE", "cuda")
        monkeypatch.setenv("IAM_DTYPE", "bfloat16")

        with (
            patch("ml.iam_ocr.AutoProcessor.from_pretrained", return_value=MagicMock()),
            patch(
                "ml.iam_ocr.AutoModelForImageTextToText.from_pretrained",
                return_value=MagicMock(),
            ) as m_base,
            patch("ml.iam_ocr.PeftModel", MagicMock()),
            patch("ml.iam_ocr._PEFT_AVAILABLE", True),
        ):
            predictor = IAMOCRPredictor()
            predictor.load()

        kwargs = m_base.call_args.kwargs
        assert kwargs["device_map"] == "cuda"
        assert kwargs["torch_dtype"] == torch.bfloat16

    def test_load_model_failure_raises_and_caches(self, monkeypatch, adapter_dir):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        monkeypatch.setenv("IAM_ADAPTER_DIR", str(adapter_dir))
        monkeypatch.setenv("IAM_DEVICE", "cpu")

        with (
            patch(
                "ml.iam_ocr.AutoProcessor.from_pretrained",
                side_effect=OSError("disk error"),
            ),
            patch("ml.iam_ocr._PEFT_AVAILABLE", True),
        ):
            predictor = IAMOCRPredictor()
            with pytest.raises(RuntimeError, match="Failed to load IAM OCR model"):
                predictor.load()
            assert predictor.is_loaded is False
            assert "disk error" in predictor.load_error

            # Second load attempt short-circuits on cached error
            with pytest.raises(RuntimeError, match="Previous load failed"):
                predictor.load()


# ---------------------------------------------------------------------------
# Factory and availability tests
# ---------------------------------------------------------------------------

class TestFactoryAndAvailability:
    def test_create_predictor_returns_instance(self):
        p = create_iam_ocr_predictor()
        assert isinstance(p, IAMOCRPredictor)
        assert p.config.enabled is False  # default

    def test_create_predictor_with_custom_config(self, monkeypatch):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        cfg = IAMOCRConfig()
        p = create_iam_ocr_predictor(cfg)
        assert p.config.enabled is True

    def test_transcribe_raises_when_disabled(self, monkeypatch):
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        with pytest.raises(RuntimeError, match="disabled"):
            transcribe_handwritten_line("fake.png")

    def test_is_iam_ocr_available_disabled(self, monkeypatch):
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        ok, msg = is_iam_ocr_available()
        assert ok is False
        assert "disabled" in msg.lower()

    def test_create_iam_ocr_fn_returns_none_when_disabled(self, monkeypatch):
        """Default config: ocr_fn factory must return None (no provider change)."""
        monkeypatch.delenv("IAM_OCR_ENABLED", raising=False)
        assert create_iam_ocr_fn() is None

    def test_create_iam_ocr_fn_returns_callable_when_enabled(self, monkeypatch):
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        fn = create_iam_ocr_fn()
        assert callable(fn)

    def test_create_iam_ocr_fn_lazily_loads_on_call(self, monkeypatch, tiny_rgb_image):
        """The returned ocr_fn must not load the model until invoked."""
        monkeypatch.setenv("IAM_OCR_ENABLED", "true")
        with (
            patch("ml.iam_ocr.AutoProcessor.from_pretrained") as m_proc,
            patch("ml.iam_ocr.AutoModelForImageTextToText.from_pretrained") as m_base,
            patch("ml.iam_ocr.PeftModel", MagicMock()) as m_peft_cls,
            patch("ml.iam_ocr._PEFT_AVAILABLE", True),
        ):
            mock_processor = MagicMock()
            fake_inputs = {
                "input_ids": MagicMock(shape=[1, 10]),
                "pixel_values": MagicMock(),
            }
            mock_processor.apply_chat_template.return_value = fake_inputs
            mock_processor.tokenizer.pad_token_id = 0
            mock_processor.tokenizer.eos_token_id = 1
            mock_processor.tokenizer.decode.return_value = "hello"
            m_proc.return_value = mock_processor

            mock_peft_model = MagicMock()
            mock_peft_model.to.return_value = mock_peft_model
            m_peft_cls.from_pretrained.return_value = mock_peft_model
            fake_param = MagicMock()
            fake_param.device = "cpu"
            mock_peft_model.parameters.return_value = iter([fake_param])
            mock_peft_model.generate.return_value = MagicMock()

            fn = create_iam_ocr_fn()
            result = fn(tiny_rgb_image)
            assert result == "hello"
            m_proc.assert_called_once()
            m_base.assert_called_once()


# ---------------------------------------------------------------------------
# Message construction tests
# ---------------------------------------------------------------------------

class TestMessageConstruction:
    def test_build_messages_contains_image_and_text(self, tiny_rgb_image):
        predictor = IAMOCRPredictor()
        msgs = predictor._build_messages(tiny_rgb_image)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        content = msgs[0]["content"]
        assert any(c.get("type") == "image" for c in content)
        assert any(c.get("type") == "text" for c in content)
        text_item = next(c for c in content if c.get("type") == "text")
        assert "Transcribe" in text_item["text"]


# ---------------------------------------------------------------------------
# Integration surface test: IAM OCR as ocr_fn into existing pipeline
# ---------------------------------------------------------------------------
# These tests require elevenlabs to be installed (ml.infer imports it at module level).
# They are skipped if the module is not available.

try:
    from ml.infer import predict_and_narrate

    _INFER_AVAILABLE = True
except ImportError:
    _INFER_AVAILABLE = False


@pytest.mark.skipif(not _INFER_AVAILABLE, reason="elevenlabs not installed; ml.infer cannot be imported")
class TestPipelineIntegration:
    def test_iam_as_ocr_fn_feeds_existing_extraction(self, monkeypatch):
        """IAM OCR plugs into predict_and_narrate via the existing ocr_fn hook.

        Uses mode='baseline' so no Gemini/Adaption network calls occur.
        Verifies image bytes -> ocr_fn -> baseline text extraction path only.
        """
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

        # Simulate the exact call the app would make with IAM enabled:
        #   ocr_fn=iam_predictor.predict
        mock_ocr_fn = MagicMock(return_value="Tab Dolo 650 1-0-1 After food x 3d")
        mock_el = MagicMock()
        mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])

        result = predict_and_narrate(
            b"fake-png-bytes",
            language="en",
            generate_audio=False,
            mode="baseline",
            ocr_fn=mock_ocr_fn,
            elevenlabs_client=mock_el,
        )
        mock_ocr_fn.assert_called_once_with(b"fake-png-bytes")
        assert result["medications"], "Expected baseline parser to consume IAM OCR output"
        drugs = [m["drug_name"] for m in result["medications"]]
        assert any("Dolo" in d for d in drugs)

    def test_text_input_bypasses_ocr_fn(self):
        """Text input must NOT route through ocr_fn (IAM is image-only)."""
        mock_ocr_fn = MagicMock()
        mock_el = MagicMock()
        mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])

        # Text input (not image) - should NOT call ocr_fn
        result = predict_and_narrate(
            "Tab Dolo 650 1-0-1 After food x 3d",
            language="en",
            generate_audio=False,
            mode="baseline",
            ocr_fn=mock_ocr_fn,
            elevenlabs_client=mock_el,
        )
        mock_ocr_fn.assert_not_called()
        assert result["medications"]
        drugs = [m["drug_name"] for m in result["medications"]]
        assert any("Dolo" in d for d in drugs)

        mock_ocr_fn = MagicMock()
        predict_and_narrate(
            "Tab Dolo 650 1-0-1 After food x 3d",
            language="en",
            generate_audio=False,
            mode="baseline",
            ocr_fn=mock_ocr_fn,
        )
        mock_ocr_fn.assert_not_called()


# ---------------------------------------------------------------------------
# Real adapter directory static validation (file presence, no model load)
# ---------------------------------------------------------------------------

class TestRealAdapterDir:
    def test_real_adapter_dir_and_files(self):
        if not DEFAULT_ADAPTER_DIR.exists():
            pytest.skip(f"Adapter dir not present on this machine: {DEFAULT_ADAPTER_DIR}")
        assert (DEFAULT_ADAPTER_DIR / "adapter_config.json").exists()
        assert (DEFAULT_ADAPTER_DIR / "adapter_model.safetensors").exists()
        assert (DEFAULT_ADAPTER_DIR / "processor_config.json").exists()
        assert (DEFAULT_ADAPTER_DIR / "config.json").exists()

    def test_real_adapter_config_peft_lora(self):
        if not DEFAULT_ADAPTER_DIR.exists():
            pytest.skip("Adapter dir not present")
        cfg = json.loads(
            (DEFAULT_ADAPTER_DIR / "adapter_config.json").read_text(encoding="utf-8")
        )
        assert cfg["base_model_name_or_path"] == "togethercomputer/Qwen3.5-9B"
        assert cfg["peft_type"] == "LORA"

    def test_real_config_multimodal_architecture(self):
        if not DEFAULT_ADAPTER_DIR.exists():
            pytest.skip("Adapter dir not present")
        cfg = json.loads((DEFAULT_ADAPTER_DIR / "config.json").read_text(encoding="utf-8"))
        assert "Qwen3_5ForConditionalGeneration" in cfg["architectures"]
        assert "vision_config" in cfg, "Model must support vision input"

    def test_real_processor_class(self):
        if not DEFAULT_ADAPTER_DIR.exists():
            pytest.skip("Adapter dir not present")
        cfg = json.loads(
            (DEFAULT_ADAPTER_DIR / "processor_config.json").read_text(encoding="utf-8")
        )
        assert cfg.get("processor_class") == "Qwen3VLProcessor"
