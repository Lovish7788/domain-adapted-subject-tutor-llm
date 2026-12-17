"""Generate comparative evaluation and training progression charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL_JSON = Path("./eval_comparison.json")
METRICS_JSON = Path("./training_metrics.json")


def _load_latest_eval() -> dict:
    if not EVAL_JSON.exists():
        raise FileNotFoundError("eval_comparison.json not found. Run `python evaluate.py` first.")
    return json.loads(EVAL_JSON.read_text(encoding="utf-8"))


def _load_latest_train() -> dict:
    if not METRICS_JSON.exists():
        raise FileNotFoundError("training_metrics.json not found. Run `python train.py` first.")
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


def _annotate_bars(ax, rects, fmt: str = "{:.1f}", fontsize: int = 7.5, y_offset: int = 3) -> None:
    for rect in rects:
        h = rect.get_height()
        if np.isnan(h):
            continue
        ax.annotate(
            fmt.format(h),
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def build_comparison_charts(eval_data: dict) -> Path:
    """Create a 2x2 comparative evaluation chart across Base and Fine-Tuned models."""
    bt = eval_data["base_token_metrics"]
    ft = eval_data["finetuned_token_metrics"]
    br = eval_data["base_rubric_summary"]
    fr = eval_data["finetuned_rubric_summary"]

    # Historical observed runs + live Run 5 from eval_comparison.json
    models = [
        "Base\n(Qwen2.5-1.5B)",
        "Run 3\n(r=32 Attn+MLP)",
        "Run 4\n(r=32 Attn)",
        "Run 5 Final\n(Merged 4-Bit)",
    ]

    val_losses = [
        bt["val_assistant_loss"],
        1.2065,
        1.4010,
        ft["val_assistant_loss"],
    ]
    val_ppls = [
        bt["val_perplexity"],
        3.34,
        4.06,
        ft["val_perplexity"],
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = ["#64748b", "#f59e0b", "#3b82f6", "#10b981"]

    # Panel A: Validation Loss & Perplexity
    ax = axes[0, 0]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, val_losses, w, label="Val Loss", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, val_ppls, w, label="Val Perplexity", color="#10b981", alpha=0.9)
    _annotate_bars(ax, b1, "{:.2f}")
    _annotate_bars(ax, b2, "{:.2f}")
    ax.set_title("A. Validation Assistant Loss & Perplexity (Lower is Better)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(val_ppls) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    # Panel B: Token-Level Classification Metrics (%)
    ax = axes[0, 1]
    metric_names = ["Top-1 Acc", "Top-5 Acc", "Macro Prec", "Macro Rec", "Macro F1"]
    base_cls = [
        bt["token_top1_accuracy"] * 100,
        bt["token_top5_accuracy"] * 100,
        bt["token_macro_precision"] * 100,
        bt["token_macro_recall"] * 100,
        bt["token_macro_f1"] * 100,
    ]
    run3_cls = [70.85, 88.32, 53.83, 53.90, 52.65]
    run4_cls = [67.08, 86.91, 50.88, 50.99, 49.59]
    run5_cls = [
        ft["token_top1_accuracy"] * 100,
        ft["token_top5_accuracy"] * 100,
        ft["token_macro_precision"] * 100,
        ft["token_macro_recall"] * 100,
        ft["token_macro_f1"] * 100,
    ]
    xm = np.arange(len(metric_names))
    bw = 0.2
    for idx, (label, vals, col) in enumerate(
        [
            ("Base", base_cls, colors[0]),
            ("Run 3 (Attn+MLP)", run3_cls, colors[1]),
            ("Run 4 (r=32 Attn)", run4_cls, colors[2]),
            ("Run 5 (Merged Final)", run5_cls, colors[3]),
        ]
    ):
        bars = ax.bar(xm + (idx - 1.5) * bw, vals, bw, label=label, color=col, alpha=0.92)
        _annotate_bars(ax, bars, "{:.1f}", fontsize=6.5, y_offset=2)
    ax.set_title("B. Next-Token Classification Metrics (%, Higher is Better)", fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_names, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")

    # Panel C: 9-Prompt Rubric Accuracy, Precision, Recall, F1 (%)
    ax = axes[1, 0]
    rubric_names = ["Concept\nPrecision", "Concept\nRecall", "Concept\nF1-Score", "Tutor\nStructure Acc"]
    base_rub = [
        br["rubric_avg_precision"] * 100,
        br["rubric_avg_recall"] * 100,
        br["rubric_avg_f1"] * 100,
        br["structure_accuracy"] * 100,
    ]
    run3_rub = [77.8, 54.8, 62.6, 100.0]
    run4_rub = [96.3, 65.7, 76.3, 88.9]
    run5_rub = [
        fr["rubric_avg_precision"] * 100,
        fr["rubric_avg_recall"] * 100,
        fr["rubric_avg_f1"] * 100,
        fr["structure_accuracy"] * 100,
    ]
    xr = np.arange(len(rubric_names))
    for idx, (label, vals, col) in enumerate(
        [
            ("Base", base_rub, colors[0]),
            ("Run 3 (Attn+MLP)", run3_rub, colors[1]),
            ("Run 4 (r=32 Attn)", run4_rub, colors[2]),
            ("Run 5 (Merged Final)", run5_rub, colors[3]),
        ]
    ):
        bars = ax.bar(xr + (idx - 1.5) * bw, vals, bw, label=label, color=col, alpha=0.92)
        _annotate_bars(ax, bars, "{:.1f}", fontsize=7)
    ax.set_title("C. 9-Prompt Subject Tutor Rubric Quality (%, Higher is Better)", fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(rubric_names, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Inference Latency (s) & Throughput (tok/s)
    ax = axes[1, 1]
    latencies = [br["avg_latency_sec"], 38.01, 60.55, fr["avg_latency_sec"]]
    throughputs = [br["avg_tokens_per_sec"], 4.62, 5.58, fr["avg_tokens_per_sec"]]

    b_lat = ax.bar(x - w / 2, latencies, w, label="Avg Latency (s, Lower Better)", color="#ef4444", alpha=0.85)
    ax2 = ax.twinx()
    b_tok = ax2.bar(x + w / 2, throughputs, w, label="Throughput (tok/s, Higher Better)", color="#0ea5e9", alpha=0.88)
    _annotate_bars(ax, b_lat, "{:.1f}s")
    _annotate_bars(ax2, b_tok, "{:.1f}")
    ax.set_title("D. Inference Response Speed & Throughput (GTX 1650)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Avg Latency (seconds)", color="#ef4444")
    ax2.set_ylabel("Throughput (tokens/sec)", color="#0ea5e9")
    ax.set_ylim(0, max(latencies) * 1.22)
    ax2.set_ylim(0, max(throughputs) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    fig.suptitle(
        "Domain-Adapted Subject Tutor LLM: Multi-Model Evaluation & Speed Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path("./comparison_charts.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def build_training_progression_chart(train_data: dict) -> Path:
    """Create a 1x2 chart showing training loss, VRAM, and adapter size across Runs 1-5."""
    runs = [
        "Run 1\n(30 rows,\nr=16)",
        "Run 2\n(60 rows,\nr=16)",
        "Run 3\n(60 rows,\nr=32 7-mod)",
        "Run 4\n(60 rows,\nr=32 Attn)",
        "Run 5\n(90 rows,\nr=16 Merged)",
    ]
    train_losses = [1.6616, 1.4424, 1.3914, 1.5659, train_data["train_loss"]]
    eval_losses = [1.4665, 1.4182, 1.3848, 1.5760, train_data["eval_loss"]]
    peak_vrams = [2.22, 2.18, 2.48, 2.22, train_data["peak_vram_gb"]]
    adapter_mbs = [17.46, 17.46, 140.92, 33.28, 17.46]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(runs))

    # Panel 1: Loss across runs
    ax = axes[0]
    ax.plot(x, train_losses, marker="o", linewidth=2.2, label="Final Train Loss", color="#2563eb")
    ax.plot(x, eval_losses, marker="s", linewidth=2.2, label="Trainer Eval Loss", color="#ea580c")
    for xi, (tl, el) in enumerate(zip(train_losses, eval_losses)):
        ax.annotate(f"{tl:.2f}", (xi, tl), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
        ax.annotate(f"{el:.2f}", (xi, el), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8)
    ax.set_title("Training & Eval Loss Across Iterative Runs", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(runs, fontsize=8.5)
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_ylim(1.25, 1.78)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # Panel 2: Peak VRAM & Adapter Size constraints
    ax = axes[1]
    w = 0.36
    b_vram = ax.bar(x - w / 2, peak_vrams, w, label="Peak VRAM (GB)", color="#8b5cf6", alpha=0.88)
    ax.axhline(4.0, color="#7c3aed", linestyle="--", linewidth=1.3, label="GTX 1650 VRAM Limit (4.0 GB)")
    _annotate_bars(ax, b_vram, "{:.2f}GB", fontsize=7.5)
    ax.set_ylabel("Peak Training VRAM (GB)", color="#6d28d9")
    ax.set_ylim(0, 4.9)

    ax2 = ax.twinx()
    b_size = ax2.bar(x + w / 2, adapter_mbs, w, label="Adapter Size (MB)", color="#14b8a6", alpha=0.88)
    ax2.axhline(100.0, color="#dc2626", linestyle=":", linewidth=1.5, label="GitHub File Limit (100 MB)")
    _annotate_bars(ax2, b_size, "{:.1f}MB", fontsize=7.5)
    ax2.set_ylabel("LoRA Adapter Size (MB)", color="#0f766e")
    ax2.set_ylim(0, 180)

    ax.set_title("Hardware VRAM Safety & GitHub Adapter Size Limits", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(runs, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left")

    fig.suptitle("Iterative Fine-Tuning Progression & Resource Footprint", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("./training_progression_chart.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    eval_data = _load_latest_eval()
    train_data = _load_latest_train()
    p1 = build_comparison_charts(eval_data)
    p2 = build_training_progression_chart(train_data)
    print(f"Generated {p1.resolve()}")
    print(f"Generated {p2.resolve()}")


if __name__ == "__main__":
    main()
