"""IAM Handwritten OCR Integration for MedScript.

This module provides an optional OCR provider using the IAM-trained Qwen3.5-9B LoRA adapter.
The model is trained on IAM handwritten-line OCR and is intended for single-line images.

Environment Configuration:
- IAM_OCR_ENABLED: Set to "true" to enable this provider (default: false)
- IAM_ADAPTER_DIR: Override adapter directory (default: D:/MedScript_Data/models/iam_handwritten_ocr/adaption_export)
- IAM_BASE_MODEL: Override base model identifier (default: togethercomputer/Qwen3.5-9B)
- IAM_DEVICE: Override device placement (default: auto-detect CUDA/CPU)
- IAM_DTYPE: Override torch dtype (default: bfloat16 on CUDA, float32 on CPU)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

try:
    from ml.config import load_env
except ImportError:  # running directly as a script (python ml/iam_ocr.py)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ml.config import load_env

# Lazy imports for PEFT - only loaded when actually needed
try:
    from peft import PeftModel
    _PEFT_AVAILABLE = True
except ImportError:
    PeftModel = None  # type: ignore
    _PEFT_AVAILABLE = False


# Default configuration
DEFAULT_ADAPTER_DIR = Path(r"D:\MedScript_Data\models\iam_handwritten_ocr\adaption_export")
DEFAULT_BASE_MODEL = "togethercomputer/Qwen3.5-9B"


class IAMOCRConfig:
    """Runtime configuration for IAM OCR provider."""

    def __init__(self) -> None:
        load_env()
        self.enabled: bool = os.getenv("IAM_OCR_ENABLED", "false").lower() == "true"
        self.adapter_dir: Path = Path(os.getenv("IAM_ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR)))
        self.base_model: str = os.getenv("IAM_BASE_MODEL", DEFAULT_BASE_MODEL)
        self.device: str = os.getenv("IAM_DEVICE", "auto")
        self.dtype_str: str = os.getenv("IAM_DTYPE", "auto")
        self.max_new_tokens: int = int(os.getenv("IAM_MAX_NEW_TOKENS", "128"))

    def get_torch_dtype(self) -> torch.dtype:
        """Resolve torch dtype based on device and config."""
        if self.dtype_str != "auto":
            return getattr(torch, self.dtype_str)

        if self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available()):
            return torch.bfloat16
        return torch.float32

    def get_device(self) -> str:
        """Resolve device string."""
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def validate(self) -> tuple[bool, str]:
        """Validate configuration without loading model."""
        if not self.enabled:
            return False, "IAM OCR is disabled (set IAM_OCR_ENABLED=true to enable)"

        if not _PEFT_AVAILABLE:
            return False, "PEFT library not installed. Run: pip install peft"

        if not self.adapter_dir.exists():
            return False, f"Adapter directory not found: {self.adapter_dir}"

        adapter_config = self.adapter_dir / "adapter_config.json"
        if not adapter_config.exists():
            return False, f"adapter_config.json not found in {self.adapter_dir}"

        adapter_model = self.adapter_dir / "adapter_model.safetensors"
        if not adapter_model.exists():
            return False, f"adapter_model.safetensors not found in {self.adapter_dir}"

        processor_config = self.adapter_dir / "processor_config.json"
        if not processor_config.exists():
            return False, f"processor_config.json not found in {self.adapter_dir}"

        return True, "Configuration valid"


class IAMOCRPredictor:
    """IAM Handwritten OCR Predictor using Qwen3.5-VL + LoRA adapter.

    This model is trained on IAM handwritten-line OCR dataset.
    It expects single-line handwritten images, not full-page prescriptions.
    """

    def __init__(self, config: Optional[IAMOCRConfig] = None) -> None:
        self.config = config or IAMOCRConfig()
        self._model: Any = None
        self._processor: Any = None
        self._loaded: bool = False
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _load_model(self) -> None:
        """Lazy load the base model + LoRA adapter + processor."""
        if self._loaded:
            return

        if self._load_error:
            raise RuntimeError(f"Previous load failed: {self._load_error}")

        valid, msg = self.config.validate()
        if not valid:
            self._load_error = msg
            raise RuntimeError(msg)

        device = self.config.get_device()
        dtype = self.config.get_torch_dtype()

        print(f"[IAM OCR] Loading base model: {self.config.base_model}")
        print(f"[IAM OCR] Device: {device}, dtype: {dtype}")
        print(f"[IAM OCR] Loading adapter from: {self.config.adapter_dir}")

        try:
            # Load processor first (includes tokenizer + image processor)
            self._processor = AutoProcessor.from_pretrained(
                str(self.config.adapter_dir),
                trust_remote_code=True,
            )

            # Load base model - use AutoModelForImageTextToText for multimodal Qwen3.5-VL
            base_model = AutoModelForImageTextToText.from_pretrained(
                self.config.base_model,
                torch_dtype=dtype,
                device_map=device if device != "cpu" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )

            # Apply LoRA adapter
            self._model = PeftModel.from_pretrained(base_model, str(self.config.adapter_dir))
            self._model.eval()

            # Move to device if CPU (device_map handles CUDA)
            if device == "cpu":
                self._model = self._model.to("cpu")

            self._loaded = True
            print("[IAM OCR] Model loaded successfully")

        except Exception as e:
            self._load_error = str(e)
            self._loaded = False
            raise RuntimeError(f"Failed to load IAM OCR model: {e}") from e

    def load(self) -> None:
        """Explicitly load the model. Called automatically on first predict()."""
        self._load_model()

    def unload(self) -> None:
        """Unload model to free memory."""
        self._model = None
        self._processor = None
        self._loaded = False
        self._load_error = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """Preprocess image for Qwen3.5-VL processor.

        The processor expects RGB images. IAM lines are typically grayscale.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def _build_messages(self, image: Image.Image) -> list[dict[str, Any]]:
        """Build chat messages for the vision-language model.

        Uses the chat template from the adapter (Qwen3.5-VL format).
        """
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Transcribe this handwritten text line."},
                ],
            }
        ]

    def predict(self, image_input: str | Path | Image.Image | bytes) -> str:
        """Transcribe a handwritten line image.

        Args:
            image_input: Path to image, PIL Image, or image bytes.

        Returns:
            Transcribed text string.

        Raises:
            RuntimeError: If model loading fails or inference errors.
            ValueError: If input is invalid.
        """
        self._load_model()

        # Load image
        if isinstance(image_input, (str, Path)):
            image = Image.open(image_input)
        elif isinstance(image_input, bytes):
            import io
            image = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        # Preprocess
        image = self._preprocess_image(image)

        # Build messages and apply chat template
        messages = self._build_messages(image)

        # Process with processor (handles image preprocessing + tokenization)
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Move inputs to model device
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                pad_token_id=self._processor.tokenizer.pad_token_id,
                eos_token_id=self._processor.tokenizer.eos_token_id,
            )

        # Decode only the generated tokens
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][input_len:]
        text = self._processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return text.strip()

    def predict_batch(self, images: list[str | Path | Image.Image | bytes]) -> list[str]:
        """Transcribe multiple handwritten line images.

        Note: This processes sequentially. For batch inference,
        a custom collate function would be needed.
        """
        results = []
        for img in images:
            try:
                results.append(self.predict(img))
            except Exception as e:
                results.append(f"[ERROR: {e}]")
        return results


def create_iam_ocr_predictor(config: Optional[IAMOCRConfig] = None) -> IAMOCRPredictor:
    """Factory function to create IAM OCR predictor.

    Returns predictor even if disabled - check .config.enabled before use.
    """
    return IAMOCRPredictor(config)


def is_iam_ocr_available() -> tuple[bool, str]:
    """Check if IAM OCR can be used without loading the model.

    Returns:
        (available, reason)
    """
    config = IAMOCRConfig()
    return config.validate()


# Convenience function for direct use
def transcribe_handwritten_line(
    image_input: str | Path | Image.Image | bytes,
    config: Optional[IAMOCRConfig] = None,
) -> str:
    """Transcribe a single handwritten line image.

    This is the main entry point for external callers.
    """
    predictor = create_iam_ocr_predictor(config)

    if not predictor.config.enabled:
        raise RuntimeError("IAM OCR is disabled. Set IAM_OCR_ENABLED=true to enable.")

    return predictor.predict(image_input)


def create_iam_ocr_fn() -> Optional[Any]:
    """Return an ``ocr_fn`` callable for ``predict_and_narrate`` when IAM OCR is enabled.

    Returns None when IAM_OCR_ENABLED is not "true", so callers can fall back to
    their existing OCR provider (e.g. Gemini Vision). The returned callable lazily
    loads the model on first invocation.
    """
    predictor = create_iam_ocr_predictor()
    if not predictor.config.enabled:
        return None

    def ocr_fn(image_input: Any) -> str:
        return predictor.predict(image_input)

    return ocr_fn


if __name__ == "__main__":
    # Configuration validation test
    print("=== IAM OCR Configuration Test ===")
    config = IAMOCRConfig()
    print(f"Enabled: {config.enabled}")
    print(f"Adapter dir: {config.adapter_dir}")
    print(f"Base model: {config.base_model}")
    print(f"Device: {config.get_device()}")
    print(f"Dtype: {config.get_torch_dtype()}")
    print(f"PEFT available: {_PEFT_AVAILABLE}")

    valid, msg = config.validate()
    print(f"Validation: {'PASS' if valid else 'FAIL'} - {msg}")

    if valid and config.enabled:
        print("\n=== Loading Model (Lazy) ===")
        predictor = IAMOCRPredictor(config)
        try:
            predictor.load()
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Load failed (expected on CPU-only machine): {e}")
    else:
        print("\nSkipping model load (disabled or invalid config)")