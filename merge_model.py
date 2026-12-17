"""Merge ./lora_adapter into Qwen2.5-1.5B-Instruct (FP16 on CPU) for fast 4-bit inference."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path("./lora_adapter")
MERGED_DIR = Path("./merged_model")


def merge_lora_to_disk() -> Path:
    """Merge trained LoRA weights into the base model on CPU and save to ./merged_model."""
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"LoRA adapter not found at {ADAPTER_DIR.resolve()}. Run train.py first.")

    t0 = time.perf_counter()
    print(f"Loading base model ({MODEL_ID}) in float16 on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    load_kwargs: dict = {
        "torch_dtype": torch.float16,
        "device_map": "cpu",
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if hasattr(PreTrainedModel, "set_use_kernels"):
        load_kwargs["use_kernels"] = False

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))

    print("Merging LoRA weights into base model (merge_and_unload)...")
    merged_model = peft_model.merge_and_unload()
    merged_model.config.use_cache = True

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))

    elapsed = time.perf_counter() - t0
    print(f"Merged model saved to {MERGED_DIR.resolve()} in {elapsed:.1f}s.")
    return MERGED_DIR


if __name__ == "__main__":
    merge_lora_to_disk()
