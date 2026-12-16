# Detailed Project Report: Local Offline Domain-Adapted Subject Tutor LLM

**Hardware Target:** Lenovo IdeaPad Gaming 3 (Windows 11, NVIDIA GeForce GTX 1650 — 4.00 GB VRAM)  
**Repository:** `https://github.com/Lovish7788/domain-adapted-subject-tutor-llm`

---

## 1. Executive Summary

This project implements a **100% offline, domain-adapted academic tutor LLM** built on `Qwen/Qwen2.5-1.5B-Instruct` using **4-bit NF4 QLoRA Supervised Fine-Tuning (SFT)**. Rather than acting as a thin prompt-forwarding wrapper, the system trains lightweight Low-Rank Adaptation (LoRA) weights on a curated 60-example Computer Science & Neural Networks instruction dataset across three pedagogical modes:
1. **Explain Concept** — Structured intuition, mathematical formulation, and key properties.
2. **Answer Question** — Direct theoretical and comparative analysis.
3. **Generate Example** — Step-by-step numerical derivations and runnable PyTorch snippets.

Across four experimental iterations, we systematically tuned dataset scale (30 → 60 rows), loss masking (full-sequence → completion-only), LoRA capacity (`r=16` attention → `r=32` 7-module → `r=32` attention-only), and learning rate (`2e-4` → `1e-4` → `5e-5`). Our final attention-only `r=32` model (`33.28 MB` adapter, `2.22 GB` peak training VRAM) achieved **96.3% Concept Precision** (`+7.4 pp` over the unadapted base model), **76.3% Concept F1-Score** (`+1.4 pp`), and **4.06 validation perplexity** (`-13.7%` vs. base `4.70`), served locally via an offline Gradio + KaTeX web UI.

---

## 2. What We Used, How Much, and Why

### 2.1 Hardware & Runtime Environment
| Component | Specification / Quantity | Why Chosen / Constraint |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce GTX 1650 (`4.00 GB` VRAM, Turing CC 7.5, Driver `576.88`) | Consumer laptop GPU constraint; lacks native `bf16`, so `fp16` + 4-bit NF4 quantization is mandatory. |
| **Python** | `3.11.15` (isolated `.venv`) | Optimal wheel compatibility for PyTorch CUDA, `bitsandbytes`, `trl`, and `gradio` on Windows. |
| **PyTorch** | `torch-2.14.1+cu126` | Satisfies `trl>=2.6.0` and `bitsandbytes<3,>=2.6` while matching the NVIDIA CUDA 12.9 driver. |
| **Transformers** | `5.27.1` | Native Qwen2.5 tokenizer/chat template support; requires `use_kernels=False` for 100% offline loading. |
| **PEFT / TRL / BnB** | `peft-0.22.0`, `trl-1.20.0`, `bitsandbytes-0.51.0` | Enables NF4 4-bit quantization, `paged_adamw_8bit`, LoRA adapters, and `completion_only_loss=True`. |
| **UI & Plotting** | `gradio-6.33.1`, `matplotlib-3.11.2`, `scipy-1.17.1`, `datasets-5.2.0`, `accelerate-1.16.0` | Local web UI with KaTeX math rendering and dual-panel training telemetry plots. |

### 2.2 Base Model & Dataset Quantities
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0 License, `1.54B` base parameters; ~`1.0 GB` VRAM when loaded in 4-bit NF4). Selected because it fits inside 4 GB VRAM with headroom for activations and optimizer states, while retaining strong instruction-following priors.
- **Dataset (`dataset.jsonl`):** **60 verified instruction-tuning rows** (doubled from the initial 30-row starter), strictly balanced:
  - `20` **Explain Concept** (`33.3%`)
  - `20` **Answer Question** (`33.3%`)
  - `20` **Generate Example** (`33.3%`)
  - Token lengths (verified with Qwen2.5 tokenizer): `min = 153`, `max = 461`, `avg = 269.9` tokens (`0` rows exceed `max_length = 512`, guaranteeing zero mid-answer truncation during training).
- **Stratified Split:** 90/10 split via `validate_data.py` (`seed=42`) → `54` training rows (`train.jsonl`, 18 per mode) and `6` validation rows (`val.jsonl`, 2 per mode).

---

## 3. Internal Architecture & Pipeline Structure

```mermaid
flowchart LR
    D["dataset.jsonl (60 rows)"] --> V["validate_data.py"]
    V -->|"90% (54 rows)"| TR["train.jsonl"]
    V -->|"10% (6 rows)"| VA["val.jsonl"]
    TR --> T["train.py (4-bit NF4 + QLoRA + Completion-Only Loss)"]
    VA --> T
    T --> LA["lora_adapter/ (33.28 MB)"]
    T --> LC["loss_curve.png & training_metrics.json"]
    LA --> E["evaluate.py (Base vs. LoRA A/B Suite)"]
    VA --> E
    E --> ER["eval_report.md & eval_comparison.json"]
    LA --> APP["app.py (Offline Gradio + KaTeX UI @ 127.0.0.1:7860)"]
```

### Module-by-Module Internal Design

1. **`validate_data.py` (Data Integrity & Stratified Splitting)**
   - Validates every line as JSON, enforces exact message role sequence `["system", "user", "assistant"]`, checks non-empty strings, and rejects duplicate user prompts.
   - Classifies task types via deterministic mode prefixes (`Explain the concept: `, `Answer the question: `, `Generate a worked example: `) and performs a reproducible stratified 90/10 split (`seed=42`).

2. **`train.py` (Memory-Safe 4-Bit QLoRA Trainer)**
   - **Quantization:** Loads `Qwen/Qwen2.5-1.5B-Instruct` via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)` pinned to `device_map={"": 0}` (preventing `accelerate` from offloading quantized layers to CPU).
   - **Offline Compatibility:** Explicitly passes `use_kernels=False` on `transformers` 5.x so `PreTrainedModel.set_use_kernels` does not attempt to fetch `kernels-community/rotary` from Hugging Face Hub when offline.
   - **Memory Optimization:** Applies `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8` (effective batch size 8), `eval_accumulation_steps=1`, `dataloader_pin_memory=False`, and `optim="paged_adamw_8bit"` (offloading optimizer spikes to host RAM if needed).
   - **LoRA Injection:** Attaches `LoraConfig(r=32, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")` (`8,716,288` trainable parameters = `0.5615%` of total weights). Each adapted linear projection computes $h = W_0 x + \frac{\alpha}{r}(BA)x$.
   - **Completion-Only Loss Masking:** Feeds conversational `prompt` (`messages[:-1]`) and `completion` (`[messages[-1]]`) pairs with `completion_only_loss=True` so system and user prompt tokens are masked (`-100`) and 100% of gradient signal optimizes tutor answers.
   - **Checkpoint Selection & Telemetry:** Uses cosine LR decay (`lr=5e-5`, `warmup_steps=2`), evaluates every epoch, restores the lowest-`eval_loss` checkpoint (`load_best_model_at_end=True`), saves `./lora_adapter`, plots deduplicated 2-panel `loss_curve.png`, and writes `training_metrics.json`.

3. **`evaluate.py` (Offline Quantitative & Rubric Evaluation)**
   - Loads the 4-bit base model once (`use_cache=True`), evaluates both Base and attached `PeftModel` on:
     - **Token-Level Classification Metrics (`val.jsonl`, 1,276 assistant tokens):** Assistant Cross-Entropy Loss, Perplexity ($\exp(\text{loss})$), Top-1 & Top-5 Next-Token Accuracy, and Macro Precision, Macro Recall, and Macro F1 across unique target tokens.
     - **9-Prompt Subject Tutor Rubric Benchmark (3 per mode):** Checks expected technical concepts/formulas (`Concept Recall`), penalizes known factual/arithmetic errors (`Concept Precision`), computes `Concept F1`, verifies Markdown formatting (`Tutor Structure Accuracy`), and measures wall-clock latency & `tokens/s`.

4. **`app.py` (Offline 3-Mode Gradio Web Application)**
   - Configures `GRADIO_ANALYTICS_ENABLED=False` and injects `127.0.0.1,localhost` into `NO_PROXY`/`no_proxy` so Gradio's startup healthcheck never fails behind corporate/local HTTP proxies.
   - Loads cached `Qwen/Qwen2.5-1.5B-Instruct` (`local_files_only=True`, `use_kernels=False`, CPU FP32 fallback if no GPU) + `./lora_adapter` with `model.config.use_cache = True` for KV-cached decoding.
   - Prepends mode-specific prefixes (`Explain the concept: `, `Answer the question: `, `Generate a worked example: `), applies `tokenizer.apply_chat_template(..., add_generation_prompt=True)`, and renders KaTeX equations (`$$...$$`, `$...$`, `\[...\]`, `\(...\)`) inside `gr.Markdown`.

---

## 4. What We Did to Make This Project Happen (Engineering Journey & Bug Fixes)

1. **Windows Python & CUDA Torch Resolution:** Bypassed the broken Windows Store `python.exe` AppExecutionAlias by creating `.venv` with Python `3.11.15`. Discovered that `pip install -r requirements.txt` replaced `torch-2.5.1+cu121` with CPU-only `torch-2.15.0` because `trl-1.20.0` and `bitsandbytes-0.51.0` require `torch>=2.6`; resolved by purging `pip` cache (`2.82 GB`) and reinstalling `torch-2.14.1+cu126` with `--no-cache-dir --no-deps`.
2. **Offline Model Caching & `transformers` 5.x Kernel Fix:** Worked around an `hf_xet` CAS download failure using `HF_HUB_DISABLE_XET=1`, and fixed offline `ValueError` on `kernels-community/rotary` by passing `use_kernels=False` in `train.py`, `evaluate.py`, and `app.py`.
3. **Gradio Proxy & Math Rendering Fixes:** Fixed Gradio HTTP `400` startup failure on `127.0.0.1:7860/gradio_api/startup-events` by adding `127.0.0.1,localhost` to `NO_PROXY`, and enabled all four KaTeX math delimiters in `gr.Markdown`.
4. **Code Audit Bug Fixes:**
   - Added duplicate-prompt and strict `[system, user, assistant]` role-order validation in `validate_data.py`.
   - Fixed duplicate epoch-3 validation plotting in `train.py` (`log_history` deduplication by epoch), added `load_best_model_at_end=True`, `seed=42`, and `torch.cuda.reset_peak_memory_stats()`.
   - Enforced `model.config.use_cache = True` for KV-cached inference and fixed `temperature=0.0` greedy-decoding flag conflicts in `app.py`.

---

## 5. Experimental Results & Cross-Run Comparison

### 5.1 Training Progression Across All 4 Runs (GTX 1650, 4.00 GB VRAM)

| Run | Dataset | LoRA Config | Loss Mask | LR | Train Loss | Trainer Eval Loss | Peak VRAM | Adapter Size |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (Baseline)** | 30 (`27/3`) | `r=16, α=32` Attn (4.36M, 0.28%) | Full Seq | `2e-4` | `1.6616` | `1.4665` | `2.22 GB` | `17.46 MB` |
| **Run 2** | 60 (`54/6`) | `r=16, α=32` Attn (4.36M, 0.28%) | Completion | `2e-4` | `1.4424` | `1.4182` | `2.18 GB` | `17.46 MB` |
| **Run 3 (Expanded)** | 60 (`54/6`) | `r=32, α=32` Attn+MLP (36.93M, 2.34%) | Completion | `1e-4` | **`1.3914`** | **`1.3848`** | `2.48 GB` | `140.92 MB` |
| **Run 4 (Final)** | 60 (`54/6`) | `r=32, α=32` Attn (8.72M, 0.56%) | Completion | `5e-5` | `1.5659` | `1.5760` | `2.22 GB` | **`33.28 MB`** |

### 5.2 A/B Evaluation: Base Model vs. Run 3 (7-Module) vs. Run 4 (Final Attention-Only)

| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Run 3 (`r=32` Attn+MLP, `1e-4`) | Run 4 (`r=32` Attn-Only, `5e-5`) |
| :--- | :---: | :---: | :---: |
| **Val Assistant Loss (`val.jsonl`)** | `1.5478` | **`1.2065`** (`-0.3413`) | `1.4010` (`-0.1468`) |
| **Val Perplexity** | `4.70` | **`3.34`** (`-28.9%`) | `4.06` (`-13.7%`) |
| **Top-1 Next-Token Accuracy** | `66.77%` | **`70.85%`** (`+4.08 pp`) | `67.08%` (`+0.31 pp`) |
| **Top-5 Next-Token Accuracy** | `85.66%` | **`88.32%`** (`+2.66 pp`) | `86.91%` (`+1.25 pp`) |
| **Macro Token Precision** | `52.03%` | **`53.83%`** (`+1.80 pp`) | `50.88%` (`-1.15 pp`) |
| **Macro Token Recall** | `51.81%` | **`53.90%`** (`+2.09 pp`) | `50.99%` (`-0.82 pp`) |
| **Macro Token F1** | `50.38%` | **`52.65%`** (`+2.27 pp`) | `49.59%` (`-0.79 pp`) |
| **9-Prompt Concept Precision** | `88.9%` | `77.8%` | **`96.3%`** (`+7.4 pp` vs. Base) |
| **9-Prompt Concept Recall** | `69.1%` | `54.8%` | `65.7%` |
| **9-Prompt Concept F1-Score** | `75.0%` | `62.6%` | **`76.3%`** (`+1.4 pp` vs. Base) |
| **Throughput / Avg Latency** | `8.30 tok/s` (`42.22s`) | `4.62 tok/s` (`38.01s`) | `5.58 tok/s` (`60.55s`) |
| **GitHub Push Compatibility (<100 MB)** | N/A | Exceeded (`140.92 MB`) | **Pass (`33.28 MB`)** |

### 5.3 Key Analytical Findings
1. **Why Run 4 Was Selected Over Run 3:** Although Run 3 achieved the lowest validation perplexity (`3.34`) and highest token-level accuracy (`70.85%`), adapting the MLP layers (`gate_proj`, `up_proj`, `down_proj`) on only 54 rows caused catastrophic forgetting of pre-trained math/factual knowledge on unseen prompts (dropping Concept F1 from `75.0%` to `62.6%`), reduced generation throughput (`4.62 tok/s`), and exceeded GitHub's `100 MB` file limit (`140.92 MB`).
2. **Attention-Only Regularization Effect:** Restricting LoRA to attention projections (`q/k/v/o`) at `r=32` and `lr=5e-5` preserved pre-trained MLP arithmetic & factual priors while aligning tutor formatting—raising **Concept Precision to 96.3%** and **Concept F1 to 76.3%** above the base model, cutting validation perplexity by **13.7%**, and fitting comfortably in `33.28 MB`.
3. **Latency Observation:** Unmerged 4-bit `PeftModel` inference adds adapter overhead (`5.58 tok/s` vs. `8.30 tok/s` base). Defaulting `max_new_tokens=450` with `temperature=0.2` and `use_cache=True` keeps responses crisp and bounded on 4 GB VRAM.

---

## 6. Reproducibility Commands

```powershell
.\.venv\Scripts\python.exe validate_data.py
.\.venv\Scripts\python.exe train.py --offline
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe app.py
```
