"""Generate a comprehensive, publication-ready PDF report for the entire project."""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import Align, XPos, YPos
from fpdf.fonts import FontFace

PDF_PATH = Path("./Subject_Tutor_LLM_Project_Report.pdf")
EVAL_JSON = Path("./eval_comparison.json")
METRICS_JSON = Path("./training_metrics.json")


def _safe(text: str) -> str:
    """Normalize text to ASCII/Latin-1 safe characters for standard PDF fonts."""
    replacements = {
        "\u2192": "->",
        "\u2190": "<-",
        "\u00d7": "x",
        "\u2014": "--",
        "\u2013": "-",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2248": "~=",
        "\u03b1": "alpha",
        "\u03b2": "beta",
        "\u03b7": "eta",
        "\u03bb": "lambda",
        "\u2022": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


class ProjectPDF(FPDF):
    """Styled multi-page report PDF with consistent headers, footers, and wrapping tables."""

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            "Domain-Adapted Subject Tutor LLM (4-Bit QLoRA) -- Technical Project Report",
            align=Align.L,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(203, 213, 225)
        self.line(12, self.get_y(), 198, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align=Align.C)

    def section_title(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12.5)
        self.set_text_color(15, 23, 42)
        self.cell(0, 8, _safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(37, 99, 235)
        self.set_line_width(0.6)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_line_width(0.2)
        self.ln(3)

    def sub_title(self, title: str) -> None:
        self.ln(2)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(30, 58, 138)
        self.cell(0, 6.5, _safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def body_para(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.6)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 5.1, _safe(text))
        self.ln(1.5)

    def bullet(self, lead: str, text: str) -> None:
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(15, 23, 42)
        x_start = self.get_x()
        self.cell(4, 5.1, "-")
        self.write(5.1, _safe(lead + " "))
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(51, 65, 85)
        self.write(5.1, _safe(text))
        self.ln(5.8)
        self.set_x(x_start)

    def code_block(self, code: str) -> None:
        self.set_fill_color(241, 245, 249)
        self.set_draw_color(203, 213, 225)
        self.set_font("Courier", "", 8.2)
        self.set_text_color(15, 23, 42)
        self.multi_cell(0, 4.5, _safe(code), border=1, fill=True)
        self.ln(2)

    def add_wrapped_table(
        self,
        headers: list[str],
        rows: list[list[str]],
        col_widths: tuple[float, ...],
        font_size: float = 8.2,
    ) -> None:
        headings_style = FontFace(
            emphasis="BOLD",
            color=(255, 255, 255),
            fill_color=(30, 58, 138),
        )
        self.set_font("Helvetica", "", font_size)
        self.set_text_color(15, 23, 42)
        with self.table(
            col_widths=col_widths,
            headings_style=headings_style,
            line_height=5.2,
            padding=1.6,
            text_align="CENTER",
            borders_layout="ALL",
        ) as table:
            hdr = table.row()
            for h in headers:
                hdr.cell(_safe(h))
            for idx, r in enumerate(rows):
                row = table.row()
                bg = (248, 250, 252) if idx % 2 == 0 else (255, 255, 255)
                row.style = FontFace(fill_color=bg)
                for val in r:
                    row.cell(_safe(str(val)))
        self.ln(3)


def build_pdf() -> Path:
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    train_data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    bt = eval_data["base_token_metrics"]
    ft = eval_data["finetuned_token_metrics"]
    br = eval_data["base_rubric_summary"]
    fr = eval_data["finetuned_rubric_summary"]

    pdf = ProjectPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(12, 14, 12)
    pdf.add_page()

    # Cover Header Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(
        0,
        13,
        "Domain-Adapted Subject Tutor LLM",
        align=Align.C,
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_fill_color(30, 58, 138)
    pdf.cell(
        0,
        8,
        "Offline 4-Bit QLoRA Fine-Tuning, Weight Merging & Live Streaming on 4GB GPU",
        align=Align.C,
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 8.0)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        5,
        "Lenovo IdeaPad Gaming 3 (GTX 1650 4.00 GB VRAM, Windows) | github.com/Lovish7788/domain-adapted-subject-tutor-llm",
        align=Align.C,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    # Section 1
    pdf.section_title("1. Executive Summary & Project Goals")
    pdf.body_para(
        "This project builds a complete, 100% offline domain-adapted academic tutor powered by the open-weights "
        "Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0) language model. Rather than acting as a thin prompt-forwarding "
        "wrapper around an external API, the pipeline performs genuine parameter-efficient Supervised Fine-Tuning "
        "(4-bit NF4 QLoRA) on a custom 90-example Computer Science & Neural Networks instruction dataset, merges "
        "the learned adapter back into the base weights for fast inference, benchmarks every iteration against the "
        "unadapted base model, and serves a live-streaming 3-mode Gradio web interface locally."
    )
    pdf.bullet(
        "Three Pedagogical Tutor Modes:",
        "Explain Concept (structured intuition + math + properties), Answer Question (concise comparative analysis), and Generate Example (step-by-step numerical derivations and PyTorch snippets).",
    )
    pdf.bullet(
        "Headline Final Outcome (Run 5 Merged 4-Bit):",
        (
            f"Cut validation perplexity by {((ft['val_perplexity'] - bt['val_perplexity']) / bt['val_perplexity']) * 100:.1f}% "
            f"({bt['val_perplexity']:.2f} -> {ft['val_perplexity']:.2f}), boosted Top-1 next-token accuracy from "
            f"{bt['token_top1_accuracy']*100:.2f}% to {ft['token_top1_accuracy']*100:.2f}%, achieved {fr['rubric_avg_precision']*100:.1f}% "
            f"Concept Precision and {fr['structure_accuracy']*100:.1f}% Tutor Structure Accuracy, and reduced average response "
            f"latency from {br['avg_latency_sec']:.2f}s (Base) / 60.55s (unmerged Run 4) down to {fr['avg_latency_sec']:.2f}s "
            f"({fr['avg_tokens_per_sec']:.2f} tok/s) using only {train_data['peak_vram_gb']:.2f} GB peak training VRAM."
        ),
    )

    # Section 2
    pdf.section_title("2. Hardware, Software Stack & Design Choices (What, How Much, Why)")
    pdf.add_wrapped_table(
        ["Component", "Specification / Version", "Why Selected & Engineering Role"],
        [
            ["GPU Hardware", "NVIDIA GTX 1650 (4.00 GB VRAM)", "Turing CC 7.5 lacks native bf16; mandates fp16 + 4-bit NF4 + grad checkpointing"],
            ["Base Model", "Qwen2.5-1.5B-Instruct (1.54B)", "Apache-2.0 open weights; ~1.0 GB in 4-bit NF4 leaving 3 GB headroom"],
            ["Python & PyTorch", "Python 3.11.15 / torch 2.14.1+cu126", "Satisfies trl/bitsandbytes torch>=2.6 and Windows CUDA 12.9 driver"],
            ["HF Ecosystem", "transformers 5.27.1, peft 0.22.0, trl 1.20.0", "Provides Qwen2.5 chat template, LoRA injection, and completion_only_loss"],
            ["Quantization", "bitsandbytes 0.51.0 (NF4 + Double Quant)", "Compresses base weights 4x and pages AdamW 8-bit states to host RAM"],
            ["Dataset", "90 curated rows (30/30/30 split)", "81 train / 9 val; max 461 tokens (avg 263.4) -> zero truncation at 512"],
            ["UI & Reporting", "gradio 6.33.1, matplotlib, fpdf2", "Offline local web UI with KaTeX math, live streaming, charts, and PDF"],
        ],
        col_widths=(32, 56, 98),
        font_size=8.2,
    )

    # Section 3
    pdf.section_title("3. Internal Architecture & Code Structure")
    pdf.body_para(
        "The codebase is organized as a modular, reproducible pipeline where each script has a single responsibility:"
    )
    pdf.code_block(
        "dataset.jsonl (90 rows) -> validate_data.py -> train.jsonl (81) + val.jsonl (9)\n"
        "  -> train.py (4-bit NF4 + QLoRA + completion_only_loss) -> lora_adapter/ (17.46 MB)\n"
        "  -> merge_model.py (merge_and_unload on CPU) -> merged_model/ (zero PEFT overhead)\n"
        "  -> evaluate.py -> eval_report.md + eval_comparison.json -> make_charts.py -> PNG charts\n"
        "  -> app.py (4-bit merged fast path + TextIteratorStreamer + KaTeX Gradio UI @ 127.0.0.1:7860)"
    )
    pdf.bullet(
        "1. validate_data.py:",
        "Parses every line of dataset.jsonl, enforces exact [system, user, assistant] role ordering, rejects empty fields or duplicate user prompts, classifies the 3 modes via deterministic prefixes, and outputs stratified 90/10 splits (seed=42).",
    )
    pdf.bullet(
        "2. train.py:",
        "Loads Qwen2.5-1.5B-Instruct in 4-bit NF4 (compute_dtype=float16, double_quant=True, device_map={'': 0}, use_kernels=False for offline transformers 5.x). Attaches LoRA (r=16, alpha=32, dropout=0.05) on attention projections (q_proj, k_proj, v_proj, o_proj = 4,358,144 trainable params / 0.2815%). Enables activation_checkpointing, batch_size=1, grad_accum=8, cosine LR (1.5e-4), completion_only_loss=True (masks prompt tokens to -100), and load_best_model_at_end=True.",
    )
    pdf.bullet(
        "3. merge_model.py:",
        "Loads the FP16 base model on CPU, attaches ./lora_adapter, runs merge_and_unload() to fold W = W_0 + (alpha/r)BA directly into base matrices, and saves ./merged_model. Loading ./merged_model in 4-bit NF4 eliminates runtime adapter branching, doubling inference throughput.",
    )
    pdf.bullet(
        "4. evaluate.py & make_charts.py:",
        "Computes assistant-token loss, perplexity, Top-1/Top-5 next-token accuracy, macro precision/recall/F1 on val.jsonl, plus 9-prompt rubric Precision/Recall/F1, structure accuracy, and latency, then plots comparative charts.",
    )
    pdf.bullet(
        "5. app.py:",
        "Configures NO_PROXY for 127.0.0.1/localhost and GRADIO_ANALYTICS_ENABLED=False, loads ./merged_model in 4-bit NF4 (falling back to base + ./lora_adapter if unmerged), enables KV caching (use_cache=True), streams tokens live via TextIteratorStreamer, and renders LaTeX equations with KaTeX.",
    )

    # Section 4
    pdf.section_title("4. How It Works Under the Hood (ML & Systems Mechanics)")
    pdf.bullet(
        "4-Bit NF4 + Double Quantization:",
        "Pretrained neural weights follow an approximately normal distribution. NF4 maps 64-weight blocks to 16 normal-quantile bins and quantizes per-block FP32 scales to FP8 (saving ~0.37 bits/param). Weights dequantize to FP16 on the fly during matrix multiplication.",
    )
    pdf.bullet(
        "Completion-Only Loss Masking:",
        "Earlier full-sequence training spent gradient budget predicting fixed system/user prompt tokens. Formatting rows as conversational prompt/completion pairs with completion_only_loss=True sets prompt labels to -100 so 100% of cross-entropy gradients train the tutor's answer quality.",
    )
    pdf.bullet(
        "Attention-Only vs. MLP Adaptation:",
        "In transformers, MLP layers (gate_proj, up_proj, down_proj) store factual & arithmetic priors, while attention projections (q/k/v/o) govern routing and instructional style. Restricting LoRA to attention layers prevents overfitting/forgetting on 81-row SFT while keeping the adapter file compact (17.46 MB vs. 140.92 MB).",
    )
    pdf.bullet(
        "Merged 4-Bit Inference + Streaming:",
        f"Unmerged PeftModel executes two extra FP16 adapter matmuls per projection per generated token (5.58 tok/s). Merging into ./merged_model before 4-bit quantization removes those extra ops ({fr['avg_tokens_per_sec']:.2f} tok/s), and TextIteratorStreamer displays tokens in ~4.9s rather than blocking until completion.",
    )

    # Section 5
    pdf.section_title("5. Engineering Journey & Bugs Diagnosed / Fixed")
    pdf.bullet(
        "Windows Python & Torch Overwrite:",
        "Bypassed broken Windows Store python.exe alias with Python 3.11.15; resolved pip overwriting torch-2.5.1+cu121 with CPU torch-2.15.0 (caused by trl/bnb requiring torch>=2.6) by installing torch-2.14.1+cu126 with --no-cache-dir --no-deps.",
    )
    pdf.bullet(
        "Offline Hub & Kernel Failures:",
        "Worked around an hf_xet CAS download error via HF_HUB_DISABLE_XET=1 and fixed offline ValueError on kernels-community/rotary in transformers 5.27.1 by passing use_kernels=False.",
    )
    pdf.bullet(
        "Gradio Proxy 400 & Math Rendering:",
        "Fixed Gradio's localhost startup-events HTTP 400 error by appending 127.0.0.1,localhost to NO_PROXY, and added KaTeX delimiters ($$, $, \\[, \\() to gr.Markdown.",
    )
    pdf.bullet(
        "Trainer & Inference Bug Fixes:",
        "Fixed duplicate Epoch-3 eval points in loss_curve.png, enabled load_best_model_at_end=True, added torch.cuda.reset_peak_memory_stats() and seed=42, enforced use_cache=True at inference, fixed greedy sampling kwargs when temperature=0, and added CPU fallback.",
    )

    # Section 6: Clean two-part tables + Charts
    pdf.add_page()
    pdf.section_title("6. Experimental Progression & Quantitative Evaluation")
    pdf.sub_title("6.1 Training Progression Across Runs 1-5 (GTX 1650, 4.00 GB VRAM)")
    pdf.add_wrapped_table(
        ["Run", "Data (Tr/Val)", "LoRA Config & LR", "Loss Mask", "Train Loss", "Trainer Eval Loss", "Peak VRAM", "Adapter Size"],
        [
            ["Run 1 (Base MVP)", "30 (27/3)", "r=16, alpha=32 Attn (2e-4)", "Full Seq", "1.6616", "1.4665", "2.22 GB", "17.46 MB"],
            ["Run 2", "60 (54/6)", "r=16, alpha=32 Attn (2e-4)", "Completion", "1.4424", "1.4182", "2.18 GB", "17.46 MB"],
            ["Run 3 (7-Mod)", "60 (54/6)", "r=32, alpha=32 Attn+MLP (1e-4)", "Completion", "1.3914", "1.3848", "2.48 GB", "140.92 MB (>100MB)"],
            ["Run 4", "60 (54/6)", "r=32, alpha=32 Attn (5e-5)", "Completion", "1.5659", "1.5760", "2.22 GB", "33.28 MB"],
            ["Run 5 (Final)", "90 (81/9)", "r=16, alpha=32 Attn (1.5e-4)", "Completion", f"{train_data['train_loss']:.4f}", f"{train_data['eval_loss']:.4f}", f"{train_data['peak_vram_gb']:.2f} GB", "17.46 MB (Merged)"],
        ],
        col_widths=(26, 18, 42, 20, 17, 23, 18, 22),
        font_size=7.6,
    )

    pdf.sub_title("6.2 A/B Benchmark: Base vs. Fine-Tuned Models (Accuracy, Precision, Recall, F1 & Speed)")
    pdf.add_wrapped_table(
        ["Model", "Val Loss (PPL)", "Top-1 Acc", "Top-5 Acc", "Macro P / R / F1", "Concept Prec / F1", "Latency / Speed"],
        [
            [
                "Base (Qwen2.5-1.5B)",
                f"{bt['val_assistant_loss']:.4f} ({bt['val_perplexity']:.2f})",
                f"{bt['token_top1_accuracy']*100:.2f}%",
                f"{bt['token_top5_accuracy']*100:.2f}%",
                f"{bt['token_macro_precision']*100:.1f} / {bt['token_macro_recall']*100:.1f} / {bt['token_macro_f1']*100:.1f}%",
                f"{br['rubric_avg_precision']*100:.1f}% / {br['rubric_avg_f1']*100:.1f}%",
                f"{br['avg_latency_sec']:.1f}s / {br['avg_tokens_per_sec']:.1f} tok/s",
            ],
            [
                "Run 3 (r=32 7-Mod)",
                "1.2065 (3.34)",
                "70.85%",
                "88.32%",
                "53.8 / 53.9 / 52.7%",
                "77.8% / 62.6%",
                "38.0s / 4.6 tok/s",
            ],
            [
                "Run 4 (r=32 Attn)",
                "1.4010 (4.06)",
                "67.08%",
                "86.91%",
                "50.9 / 51.0 / 49.6%",
                "96.3% / 76.3%",
                "60.6s / 5.6 tok/s",
            ],
            [
                "Run 5 (Merged 4-Bit)",
                f"{ft['val_assistant_loss']:.4f} ({ft['val_perplexity']:.2f})",
                f"{ft['token_top1_accuracy']*100:.2f}%",
                f"{ft['token_top5_accuracy']*100:.2f}%",
                f"{ft['token_macro_precision']*100:.1f} / {ft['token_macro_recall']*100:.1f} / {ft['token_macro_f1']*100:.1f}%",
                f"{fr['rubric_avg_precision']*100:.1f}% / {fr['rubric_avg_f1']*100:.1f}%",
                f"{fr['avg_latency_sec']:.1f}s / {fr['avg_tokens_per_sec']:.1f} tok/s",
            ],
        ],
        col_widths=(32, 26, 17, 17, 36, 29, 29),
        font_size=7.6,
    )

    if Path("./comparison_charts.png").exists():
        pdf.sub_title("6.3 Multi-Model Evaluation Comparison Charts")
        pdf.image("./comparison_charts.png", w=184)
        pdf.ln(2)

    pdf.add_page()
    if Path("./training_progression_chart.png").exists():
        pdf.sub_title("6.4 Iterative Training Progression, VRAM Safety & GitHub Size Limits")
        pdf.image("./training_progression_chart.png", w=184)
        pdf.ln(3)

    if Path("./loss_curve.png").exists():
        pdf.sub_title("6.5 Final Run 5 Learning Curves (Loss & Next-Token Accuracy)")
        pdf.image("./loss_curve.png", w=184)
        pdf.ln(3)

    # Section 7
    pdf.section_title("7. Key Findings, Limitations & Future Improvements")
    pdf.bullet(
        "Attention-Only + Merging Wins on 4GB Laptops:",
        (
            f"Run 3 (36.93M params across Attention+MLP) minimized token loss (1.2065) but suffered out-of-distribution "
            f"math/factual drift (62.6% Rubric F1), slow throughput (4.62 tok/s), and a 140.92 MB checkpoint over GitHub's "
            f"100 MB limit. Run 5 (90 rows, attention-only r=16, merged 4-bit) achieved {fr['rubric_avg_precision']*100:.1f}% "
            f"Concept Precision, {fr['structure_accuracy']*100:.1f}% Structure Accuracy, {ft['token_top1_accuracy']*100:.2f}% "
            f"Top-1 Accuracy, -29.0% perplexity, and {fr['avg_latency_sec']:.2f}s average latency ({fr['avg_tokens_per_sec']:.2f} tok/s)."
        ),
    )
    pdf.bullet(
        "Observed Small-Model Arithmetic Limits:",
        "On multi-step numerical derivations (e.g., Softmax exponentials on [2.0, 1.0, 0.1]), a 1.5B 4-bit model without a calculator tool can still make mental exp() arithmetic errors or truncate if max_new_tokens is set low (320).",
    )
    pdf.bullet(
        "Recommended Next Steps:",
        "1) Expand dataset.jsonl to 300-500+ curriculum examples for broader recall; 2) Export ./merged_model to GGUF (Q4_K_M) for llama.cpp/Ollama (~25-45 tok/s on GTX 1650); 3) Attach a lightweight Python sympy/math evaluator tool for guaranteed arithmetic precision in worked examples.",
    )

    pdf.output(str(PDF_PATH))
    print(f"Generated PDF report at {PDF_PATH.resolve()}")
    return PDF_PATH


if __name__ == "__main__":
    build_pdf()
