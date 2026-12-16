"""Memory-safe 4-bit QLoRA fine-tuning for Qwen2.5-1.5B-Instruct on 4GB-6GB VRAM."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path("./lora_adapter")
CHECKPOINT_DIR = Path("./checkpoints")
LOSS_PLOT_PATH = Path("./loss_curve.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3).")
    parser.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length (default: 512).")
    parser.add_argument("--offline", action="store_true", help="Load base model from local cache only.")
    return parser.parse_args()


def load_model_and_tokenizer(offline: bool = False):
    """Load base model in 4-bit NF4 quantization and configure tokenizer."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=offline,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict = {
        "quantization_config": bnb_config,
        "device_map": {"": 0},
        "local_files_only": offline,
        "trust_remote_code": False,
    }
    if hasattr(PreTrainedModel, "set_use_kernels"):
        load_kwargs["use_kernels"] = False

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return model, tokenizer, lora_config


def build_sft_config(epochs: int, max_seq_length: int) -> SFTConfig:
    """Construct SFTConfig safely across trl versions."""
    sig = inspect.signature(SFTConfig.__init__).parameters
    kwargs: dict = {
        "output_dir": str(CHECKPOINT_DIR),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "eval_accumulation_steps": 1,
        "num_train_epochs": epochs,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "fp16": True,
        "bf16": False,
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "dataloader_pin_memory": False,
        "gradient_checkpointing": True,
        "report_to": "none",
    }

    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"

    if "max_seq_length" in sig:
        kwargs["max_seq_length"] = max_seq_length
    elif "max_length" in sig:
        kwargs["max_length"] = max_seq_length

    if "dataset_text_field" in sig:
        kwargs["dataset_text_field"] = "text"

    if "packing" in sig:
        kwargs["packing"] = False

    return SFTConfig(**kwargs)


def build_sft_trainer(
    model,
    tokenizer,
    lora_config: LoraConfig,
    sft_config: SFTConfig,
    train_dataset,
    eval_dataset,
) -> SFTTrainer:
    """Instantiate SFTTrainer safely across trl versions."""
    sig = inspect.signature(SFTTrainer.__init__).parameters
    kwargs: dict = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": lora_config,
    }

    if "processing_class" in sig:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in sig:
        kwargs["dataset_text_field"] = "text"

    return SFTTrainer(**kwargs)


def save_loss_plot(log_history: list[dict], out_path: Path) -> None:
    """Plot training and validation loss curves by epoch."""
    train_epochs, train_losses = [], []
    eval_epochs, eval_losses = [], []

    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            train_epochs.append(entry["epoch"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "epoch" in entry:
            eval_epochs.append(entry["epoch"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(8, 5))
    if train_losses:
        plt.plot(train_epochs, train_losses, marker="o", linewidth=2, label="Training Loss")
    if eval_losses:
        plt.plot(eval_epochs, eval_losses, marker="s", linewidth=2, label="Validation Loss")

    plt.title("QLoRA Fine-Tuning Loss Curve (Qwen2.5-1.5B-Instruct)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA training, but torch.cuda.is_available() is False.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Using GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")

    train_file = Path("train.jsonl")
    val_file = Path("val.jsonl")
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError("train.jsonl / val.jsonl not found. Run `python validate_data.py` first.")

    model, tokenizer, lora_config = load_model_and_tokenizer(offline=args.offline)

    raw_datasets = load_dataset("json", data_files={"train": str(train_file), "validation": str(val_file)})

    def format_chat(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    formatted_datasets = raw_datasets.map(
        format_chat,
        remove_columns=raw_datasets["train"].column_names,
    )

    sft_config = build_sft_config(epochs=args.epochs, max_seq_length=args.max_seq_length)
    trainer = build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        lora_config=lora_config,
        sft_config=sft_config,
        train_dataset=formatted_datasets["train"],
        eval_dataset=formatted_datasets["validation"],
    )

    trainer.model.print_trainable_parameters()
    print(f"\nStarting QLoRA training for {args.epochs} epoch(s)...")
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    save_loss_plot(trainer.state.log_history, LOSS_PLOT_PATH)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print("\nTraining complete!")
    print(f"  Train loss       : {train_result.training_loss:.4f}")
    if "eval_loss" in eval_metrics:
        print(f"  Validation loss  : {eval_metrics['eval_loss']:.4f}")
    print(f"  Peak VRAM usage  : {peak_vram_gb:.2f} GB")
    print(f"  Saved LoRA       : {ADAPTER_DIR.resolve()}")
    print(f"  Saved loss plot  : {LOSS_PLOT_PATH.resolve()}")


if __name__ == "__main__":
    main()
