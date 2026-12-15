# IAM Handwritten OCR Integration: Technical Feasibility & Execution Plan

## 1. Overview
The IAM Handwriting OCR adapter (`D:\MedScript_Data\models\iam_handwritten_ocr\adaption_export\`) is a PEFT LoRA module trained on `togethercomputer/Qwen3.5-9B`. This is a multimodal model (Vision + Language).

## 2. Technical Assessment
- **Base Model:** `Qwen3.5-9B` (9 billion parameters).
- **Inference Constraints:**
    - Loading the base model in float32 would require >20GB RAM, exceeding your 16GB limit.
    - float16/bfloat16 might fit in ~18GB, still risky on 16GB Windows system.
- **Dependency Audit (ml/iam_ocr.py):**
    - The existing `IAMOCRPredictor` uses `AutoModelForCausalLM` and `PeftModel`.
    - It attempts `device_map="cpu"` and `torch.float32`. This configuration is guaranteed to crash on OOM for a 9B model.
    - Integration requires a more resource-efficient approach (e.g., quantization or external inference).

## 3. Feasible Inference Options

| Strategy | Resource Req | Complexity | Trade-off |
| :--- | :--- | :--- | :--- |
| **Remote Server** | Low (Client-side) | Medium | Requires network, potential latency. |
| **GGUF / llama.cpp** | Medium (~6-8GB RAM) | High | Requires conversion, loses easy PEFT integration. |
| **CPU Offloading** | High (Disk speed) | Low | Extremely slow inference (seconds/token). |
| **ONNX Export** | High (Init) | High | Requires conversion, difficult with multimodal PEFT. |

## 4. Recommended Execution Plan

1. **Option A (Recommended for 16GB): Remote Inference.**
   Deploy a vLLM/TGI container on a machine with >24GB RAM or cloud GPU instance. Point `IAMOCRPredictor` to this endpoint. This guarantees speed and stability.
   
2. **Option B (Local): llama.cpp + GGUF (Experimental).**
   Quantize the base model to 4-bit (GGUF). PEFT adapter merging is non-trivial with this path. Only recommended if offline operation is mandatory.

## 5. Next Steps for Approval
- **Do you authorize exploring a remote inference setup?** (Recommended for performance)
- **Do you prefer to attempt local 4-bit quantization?** (Risky, significant setup time)
- **Do you authorize removing the `load()` implementation in `ml/iam_ocr.py` until a stable inference backend is defined?** (Prevents accidental crashes)
