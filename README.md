# Domain-Adapted Subject Tutor LLM (4-Bit QLoRA)

A local, completely offline academic tutor fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` using **4-bit NF4 QLoRA** on Windows with an NVIDIA GPU (4GB–6GB VRAM, verified on NVIDIA GeForce GTX 1650 4.00 GB).

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete architecture, experimental progression across 4 training runs, bug-fix log, and detailed A/B analysis.

## Tutor Modes
1. **Explain Concept** — Structured intuition, mathematical formulation, and key properties.
2. **Answer Question** — Direct theoretical and comparative answers.
3. **Generate Example** — Step-by-step solved numerical examples and PyTorch snippets.

---

## Project Scope, Licenses & Requirements

- **AI/ML Capability:** Real 4-bit QLoRA Supervised Fine-Tuning (`train.py`) with completion-only loss masking and best-checkpoint restoration, producing a `33.28 MB` LoRA adapter (`./lora_adapter`), 2-panel loss/accuracy curve (`./loss_curve.png`), structured training metrics (`./training_metrics.json`), and an offline A/B evaluation suite (`evaluate.py`).
- **Base Model & License:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0 License).
- **Dataset Source:** Custom curated `dataset.jsonl` (60 verified instruction-tuning rows: 20 Concept Explanations, 20 Q&A pairs, 20 Worked Examples on Computer Science & Neural Networks fundamentals), split 90/10 stratified into `train.jsonl` (54 rows) and `val.jsonl` (6 rows) via `validate_data.py`.
- **Dependencies:** PyTorch CUDA (`torch-2.14.1+cu126`) plus `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`, `gradio`, `scipy`, and `matplotlib` (zero paid/hosted API dependencies).
- **Hosting Requirements:** Runs 100% locally and offline on Windows with a 4GB–6GB VRAM NVIDIA GPU (peak training VRAM observed: **2.22 GB**).

---

## Final Training & Evaluation Results

### QLoRA Configuration & Training Summary (`train.py`)
| Parameter / Metric | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4, double quant, FP16 compute) |
| LoRA Config | `r=32`, `lora_alpha=32`, `dropout=0.05`, `q_proj/k_proj/v_proj/o_proj` |
| Trainable Parameters | `8,716,288 / 1,552,430,592` (`0.5615%`) |
| Training Schedule | 3 epochs, batch size `1`, grad accum `8`, `lr=5e-5` cosine, `warmup_steps=2`, `max_length=512`, `completion_only_loss=True`, `load_best_model_at_end=True` |
| Final Train Loss / Eval Loss | `1.5659` / `1.5760` |
| Peak GPU VRAM | `2.22 GB / 4.00 GB` (`NVIDIA GeForce GTX 1650`) |
| Adapter Weight Size | `33.28 MB` (`lora_adapter/adapter_model.safetensors`) |

![Training and Validation Loss Curve](loss_curve.png)

### Offline A/B Benchmark (`evaluate.py` — Base vs. Fine-Tuned QLoRA)
| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Fine-Tuned QLoRA (`./lora_adapter`) | Delta |
| :--- | :---: | :---: | :---: |
| **Val Assistant Loss (`val.jsonl`)** | `1.5478` | **`1.4010`** | `-0.1468` |
| **Val Perplexity** | `4.70` | **`4.06`** | **`-13.7%`** |
| **Top-1 Next-Token Accuracy** | `66.77%` | **`67.08%`** | `+0.31 pp` |
| **Top-5 Next-Token Accuracy** | `85.66%` | **`86.91%`** | `+1.25 pp` |
| **9-Prompt Concept Precision** | `88.9%` | **`96.3%`** | **`+7.4 pp`** |
| **9-Prompt Concept F1-Score** | `75.0%` | **`76.3%`** | **`+1.4 pp`** |

See [eval_report.md](eval_report.md) for full side-by-side held-out generations across all 3 modes and [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete 4-run ablation study.

---

## Repository Structure

```text
.
├── dataset.jsonl           # 60 curated CS/NN tutor examples (20 per mode)
├── validate_data.py        # Schema/role/duplicate validator + stratified 90/10 splitter
├── train.jsonl             # 54 training rows (generated)
├── val.jsonl               # 6 validation rows (generated)
├── train.py                # 4-bit QLoRA training + loss/accuracy plotting
├── evaluate.py             # Offline A/B benchmark (Accuracy, Precision, Recall, F1, PPL)
├── eval_report.md          # Side-by-side evaluation report
├── eval_comparison.json    # Structured evaluation metrics & outputs
├── training_metrics.json   # Per-epoch training & validation telemetry
├── loss_curve.png          # 2-panel loss & token accuracy plot
├── PROJECT_REPORT.md       # Detailed engineering & experimental report
├── app.py                  # Offline 3-mode Gradio web interface + KaTeX math
├── requirements.txt        # Python package dependencies
└── lora_adapter/           # Trained LoRA weights (33.28 MB) + tokenizer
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

# 6. Run offline A/B evaluation (saves ./eval_report.md and ./eval_comparison.json)
.\.venv\Scripts\python.exe evaluate.py

# 7. Launch the offline 3-mode Gradio web interface
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860` in your browser once `app.py` starts.
