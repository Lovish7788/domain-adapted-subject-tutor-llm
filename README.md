# Domain-Adapted Subject Tutor LLM (4-Bit QLoRA + Fast Merged Inference)

A local, completely offline academic tutor fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` using **4-bit NF4 QLoRA** on Windows with an NVIDIA GPU (4GB–6GB VRAM, verified on NVIDIA GeForce GTX 1650 4.00 GB).

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete architecture, experimental progression across 5 training runs, bug-fix log, and detailed A/B analysis.

## Tutor Modes
1. **Explain Concept** — Structured intuition, mathematical formulation, and key properties.
2. **Answer Question** — Direct theoretical and comparative answers.
3. **Generate Example** — Step-by-step solved numerical examples and PyTorch snippets.

---

## Project Scope, Licenses & Requirements

- **AI/ML Capability:** Real 4-bit QLoRA Supervised Fine-Tuning (`train.py`) with completion-only loss masking and best-checkpoint restoration, producing a `17.46 MB` LoRA adapter (`./lora_adapter`), `merge_model.py` for zero-overhead merged 4-bit inference (`./merged_model`), 2-panel loss/accuracy curve (`./loss_curve.png`), structured training metrics (`./training_metrics.json`), and an offline A/B evaluation suite (`evaluate.py`).
- **Base Model & License:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0 License).
- **Dataset Source:** Custom curated `dataset.jsonl` (90 verified instruction-tuning rows: 30 Concept Explanations, 30 Q&A pairs, 30 Worked Examples on Computer Science & Neural Networks fundamentals), split 90/10 stratified into `train.jsonl` (81 rows) and `val.jsonl` (9 rows) via `validate_data.py`.
- **Dependencies:** PyTorch CUDA (`torch-2.14.1+cu126`) plus `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`, `gradio`, `scipy`, and `matplotlib` (zero paid/hosted API dependencies).
- **Hosting Requirements:** Runs 100% locally and offline on Windows with a 4GB–6GB VRAM NVIDIA GPU (peak training VRAM observed: **2.18 GB**).

---

## Final Training & Evaluation Results (Run 5 — Merged 4-Bit)

| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Fine-Tuned Merged 4-Bit (`./merged_model`) | Delta |
| :--- | :---: | :---: | :---: |
| **Val Assistant Loss (`val.jsonl`)** | `1.7961` | **`1.4535`** | `-0.3426` |
| **Val Perplexity** | `6.03` | **`4.28`** | **`-29.0%`** |
| **Top-1 Next-Token Accuracy** | `62.87%` | **`67.77%`** | **`+4.90 pp`** |
| **Top-5 Next-Token Accuracy** | `82.57%` | **`84.95%`** | `+2.38 pp` |
| **Macro Token Precision / Recall / F1** | `45.75%` / `45.77%` / `44.17%` | **`47.91%` / `48.20%` / `46.64%`** | **`+2.16 / +2.43 / +2.47 pp`** |
| **9-Prompt Concept Precision** | `100.0%` | **`100.0%`** | `0` forbidden errors |
| **9-Prompt Tutor Structure Accuracy** | `88.9%` | **`100.0%`** | **`+11.1 pp`** |
| **Avg Response Latency / Speed** | `32.27s` (`10.07 tok/s`) | **`17.06s` (`11.22 tok/s`)** | **`-15.21s` (~2× faster than Base!)** |

![Training and Validation Loss Curve](loss_curve.png)

![Multi-Model Evaluation Comparison](comparison_charts.png)

See [eval_report.md](eval_report.md) for full side-by-side held-out generations across all 3 modes, [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete 5-run ablation study, and [Subject_Tutor_LLM_Project_Report.pdf](Subject_Tutor_LLM_Project_Report.pdf) for the formatted PDF report.

---

## Repository Structure

```text
.
├── dataset.jsonl           # 90 curated CS/NN tutor examples (30 per mode)
├── validate_data.py        # Schema/role/duplicate validator + stratified 90/10 splitter
├── train.jsonl             # 81 training rows (generated)
├── val.jsonl               # 9 validation rows (generated)
├── train.py                # 4-bit QLoRA training + loss/accuracy plotting
├── merge_model.py          # Merges ./lora_adapter into ./merged_model for fast 4-bit inference
├── evaluate.py             # Offline A/B benchmark (Accuracy, Precision, Recall, F1, PPL, Latency)
├── make_charts.py          # Generates comparative evaluation & progression PNG charts
├── generate_pdf.py         # Builds Subject_Tutor_LLM_Project_Report.pdf
├── eval_report.md          # Side-by-side evaluation report
├── eval_comparison.json    # Structured evaluation metrics & outputs
├── training_metrics.json   # Per-epoch training & validation telemetry
├── loss_curve.png          # 2-panel loss & token accuracy plot
├── comparison_charts.png   # 4-panel multi-model evaluation & speed comparison
├── training_progression_chart.png # Cross-run loss, VRAM & adapter size chart
├── PROJECT_REPORT.md       # Detailed engineering & experimental report
├── Subject_Tutor_LLM_Project_Report.pdf # Full printable technical project PDF report
├── app.py                  # Offline 3-mode streaming Gradio web UI + KaTeX math
├── requirements.txt        # Python package dependencies
└── lora_adapter/           # Trained LoRA weights (17.46 MB) + tokenizer
```

---

## Setup & Usage (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA support first (cu126 satisfies trl/bitsandbytes torch>=2.6)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. Install remaining dependencies
pip install -r requirements.txt --no-deps  # or pip install -r requirements.txt if torch>=2.6 is satisfied

# 4. Validate dataset.jsonl and create 90/10 train.jsonl and val.jsonl splits
.\.venv\Scripts\python.exe validate_data.py

# 5. Run 4-bit QLoRA fine-tuning (saves ./lora_adapter, ./loss_curve.png, ./training_metrics.json)
.\.venv\Scripts\python.exe train.py --offline

# 6. Merge LoRA weights for ~2x faster inference (creates local ./merged_model)
.\.venv\Scripts\python.exe merge_model.py

# 7. Run offline A/B evaluation (saves ./eval_report.md and ./eval_comparison.json)
.\.venv\Scripts\python.exe evaluate.py

# 8. Launch the offline 3-mode streaming Gradio web interface
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860` in your browser once `app.py` starts.
