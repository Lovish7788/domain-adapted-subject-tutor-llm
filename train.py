"""Memory-safe 4-bit QLoRA fine-tuning for Qwen2.5-1.5B-Instruct on 4GB-6GB VRAM."""

from __future__ import annotations

import argparse
import inspect
import json
import math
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
METRICS_PATH = Path("./training_metrics.json")

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3).")
    parser.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length (default: 512).")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate (default: 1.5e-4).")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32).")
    parser.add_argument("--offline", action="store_true", help="Load base model from local cache only.")
    return parser.parse_args()


def load_model_and_tokenizer(lora_r: int, lora_alpha: int, offline: bool = False):
    """Load base model in 4-bit NF4 quantization and configure tokenizer + LoRA."""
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
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=DEFAULT_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return model, tokenizer, lora_config


def build_sft_config(
    epochs: int,
    max_seq_length: int,
    lr: float,
    use_completion_only: bool,
) -> SFTConfig:
    """Construct SFTConfig safely across trl versions."""
    sig = inspect.signature(SFTConfig.__init__).parameters
    kwargs: dict = {
        "output_dir": str(CHECKPOINT_DIR),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "eval_accumulation_steps": 1,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "fp16": True,
        "bf16": False,
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "dataloader_pin_memory": False,
        "seed": 42,
        "data_seed": 42,
        "report_to": "none",
    }

    if "activation_checkpointing" in sig:
        kwargs["activation_checkpointing"] = True
    else:
        kwargs["gradient_checkpointing"] = True

    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"

    if "max_seq_length" in sig:
        kwargs["max_seq_length"] = max_seq_length
    elif "max_length" in sig:
        kwargs["max_length"] = max_seq_length

    if use_completion_only and "completion_only_loss" in sig:
        kwargs["completion_only_loss"] = True
    elif "dataset_text_field" in sig:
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
    use_completion_only: bool,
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

    if not use_completion_only and "dataset_text_field" in sig:
        kwargs["dataset_text_field"] = "text"

    return SFTTrainer(**kwargs)


def save_loss_plot(log_history: list[dict], out_path: Path) -> None:
    """Save a deduplicated 2-panel plot of Loss and Mean Token Accuracy across epochs."""
    train_loss_by_epoch: dict[float, float] = {}
    eval_loss_by_epoch: dict[float, float] = {}
    train_acc_by_epoch: dict[float, float] = {}
    eval_acc_by_epoch: dict[float, float] = {}

    for entry in log_history:
        raw_epoch = entry.get("epoch")
        if raw_epoch is None:
            continue
        epoch = round(float(raw_epoch), 4)
        if "loss" in entry:
            train_loss_by_epoch[epoch] = float(entry["loss"])
        if "eval_loss" in entry:
            eval_loss_by_epoch[epoch] = float(entry["eval_loss"])
        if "mean_token_accuracy" in entry:
            train_acc_by_epoch[epoch] = float(entry["mean_token_accuracy"]) * 100.0
        if "eval_mean_token_accuracy" in entry:
            eval_acc_by_epoch[epoch] = float(entry["eval_mean_token_accuracy"]) * 100.0

    has_acc = bool(train_acc_by_epoch or eval_acc_by_epoch)
    fig, axes = plt.subplots(1, 2 if has_acc else 1, figsize=(12 if has_acc else 8, 4.8))
    if not has_acc:
        axes = [axes]

    ax_loss = axes[0]
    if train_loss_by_epoch:
        xs = sorted(train_loss_by_epoch)
        ax_loss.plot(xs, [train_loss_by_epoch[x] for x in xs], marker="o", linewidth=2, label="Training Loss")
    if eval_loss_by_epoch:
        xs = sorted(eval_loss_by_epoch)
        ax_loss.plot(xs, [eval_loss_by_epoch[x] for x in xs], marker="s", linewidth=2, label="Validation Loss")
    ax_loss.set_title("Loss Curve (4-Bit QLoRA)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()

    if has_acc:
        ax_acc = axes[1]
        if train_acc_by_epoch:
            xs = sorted(train_acc_by_epoch)
            ax_acc.plot(xs, [train_acc_by_epoch[x] for x in xs], marker="o", linewidth=2, label="Train Token Accuracy")
        if eval_acc_by_epoch:
            xs = sorted(eval_acc_by_epoch)
            ax_acc.plot(xs, [eval_acc_by_epoch[x] for x in xs], marker="s", linewidth=2, label="Val Token Accuracy")
        ax_acc.set_title("Next-Token Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, linestyle="--", alpha=0.4)
        ax_acc.legend()

    fig.suptitle("Qwen2.5-1.5B-Instruct Subject Tutor Fine-Tuning", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA training, but torch.cuda.is_available() is False.")

    torch.cuda.reset_peak_memory_stats()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Using GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")

    train_file = Path("train.jsonl")
    val_file = Path("val.jsonl")
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError("train.jsonl / val.jsonl not found. Run `python validate_data.py` first.")

    model, tokenizer, lora_config = load_model_and_tokenizer(
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        offline=args.offline,
    )
    raw_datasets = load_dataset("json", data_files={"train": str(train_file), "validation": str(val_file)})

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    use_completion_only = "completion_only_loss" in sft_sig

    if use_completion_only:
        def format_prompt_completion(example: dict) -> dict:
            msgs = example["messages"]
            _ = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            return {
                "prompt": msgs[:-1],
                "completion": [msgs[-1]],
            }

        formatted_datasets = raw_datasets.map(
            format_prompt_completion,
            remove_columns=raw_datasets["train"].column_names,
        )
    else:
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

    sft_config = build_sft_config(
        epochs=args.epochs,
        max_seq_length=args.max_seq_length,
        lr=args.lr,
        use_completion_only=use_completion_only,
    )
    trainer = build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        lora_config=lora_config,
        sft_config=sft_config,
        train_dataset=formatted_datasets["train"],
        eval_dataset=formatted_datasets["validation"],
        use_completion_only=use_completion_only,
    )

    trainable_params, all_params = trainer.model.get_nb_trainable_parameters()
    trainer.model.print_trainable_parameters()
    print(f"LoRA config: r={args.lora_r}, alpha={args.lora_alpha}, targets={DEFAULT_TARGET_MODULES}")
    print(f"Completion-only loss masking: {use_completion_only} | lr={args.lr}")
    print(
        f"Starting QLoRA training for {args.epochs} epoch(s) on "
        f"{len(formatted_datasets['train'])} train / {len(formatted_datasets['validation'])} val rows..."
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    save_loss_plot(trainer.state.log_history, LOSS_PLOT_PATH)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    eval_loss = eval_metrics.get("eval_loss")
    metrics_payload = {
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "total_vram_gb": round(vram_gb, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": DEFAULT_TARGET_MODULES,
        "max_seq_length": args.max_seq_length,
        "completion_only_loss": use_completion_only,
        "train_examples": len(formatted_datasets["train"]),
        "val_examples": len(formatted_datasets["validation"]),
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_pct": round((trainable_params / all_params) * 100.0, 4),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_loss), 4) if eval_loss is not None else None,
        "eval_perplexity": round(math.exp(float(eval_loss)), 4) if eval_loss is not None else None,
        "eval_mean_token_accuracy": (
            round(float(eval_metrics["eval_mean_token_accuracy"]), 4)
            if "eval_mean_token_accuracy" in eval_metrics
            else None
        ),
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0.0)), 2),
        "log_history": trainer.state.log_history,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nTraining complete!")
    print(f"  Train loss       : {train_result.training_loss:.4f}")
    if eval_loss is not None:
        print(f"  Validation loss  : {eval_loss:.4f} (PPL: {math.exp(eval_loss):.2f})")
    print(f"  Peak VRAM usage  : {peak_vram_gb:.2f} GB")
    print(f"  Saved LoRA       : {ADAPTER_DIR.resolve()}")
    print(f"  Saved loss plot  : {LOSS_PLOT_PATH.resolve()}")
    print(f"  Saved metrics    : {METRICS_PATH.resolve()}")


if __name__ == "__main__":
    main()
