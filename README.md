# Domain-Adapted Subject Tutor LLM (4-Bit QLoRA)

A local, offline academic tutor fine-tuned from `Qwen/Qwen2.5-1.5B-Instruct` using 4-bit QLoRA on Windows with an NVIDIA GPU (4GB–6GB VRAM, tested on GTX 1650 4GB).

## Tutor Modes
1. **Explain Concept** — Structured intuition, mathematical formulation, and key properties.
2. **Answer Question** — Direct theoretical and comparative answers.
3. **Generate Example** — Step-by-step solved numerical examples and PyTorch snippets.

## Project Scope, Licenses & Requirements

- **AI/ML Capability:** Real 4-bit QLoRA Supervised Fine-Tuning (`train.py`) producing a domain-adapted LoRA adapter (`./lora_adapter`) and training/validation loss plot (`./loss_curve.png`), served offline via `app.py`.
- **Base Model & License:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0 License).
- **Dataset Source:** Custom curated `dataset.jsonl` (30 starter instruction-tuning rows across Concept Explanations, Q&A, and Worked Examples on Computer Science & Neural Networks fundamentals), split 90/10 into `train.jsonl` and `val.jsonl` via `validate_data.py`.
- **Dependencies:** PyTorch (CUDA build) plus `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`, `gradio`, `scipy`, and `matplotlib` (no external paid APIs required).
- **Hosting Requirements:** Runs 100% locally and offline on Windows with an NVIDIA GPU (4GB–6GB VRAM, verified on GTX 1650 4GB).

## Setup (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA support first (cu126 satisfies trl/bitsandbytes torch>=2.6)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. Install remaining dependencies
pip install -r requirements.txt --no-deps  # or pip install -r requirements.txt if torch>=2.6 is satisfied
```

## Usage

```powershell
# 1. Validate dataset.jsonl and create 90/10 train.jsonl and val.jsonl splits
.\.venv\Scripts\python.exe validate_data.py

# 2. Run 4-bit QLoRA fine-tuning (saves ./lora_adapter and ./loss_curve.png)
.\.venv\Scripts\python.exe train.py

# 3. Launch the offline 3-mode Gradio web interface
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:7860` in your browser once `app.py` starts.
