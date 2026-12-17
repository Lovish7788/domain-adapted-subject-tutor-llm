"""Offline A/B evaluation: Accuracy, Precision, Recall, F1, Perplexity & Latency."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path("./lora_adapter")
MERGED_DIR = Path("./merged_model")
VAL_PATH = Path("./val.jsonl")
REPORT_MD = Path("./eval_report.md")
REPORT_JSON = Path("./eval_comparison.json")

SYSTEM_PROMPT = (
    "You are an expert subject tutor. Provide clear, structured explanations, "
    "accurate answers, and step-by-step worked examples."
)

# 9-prompt rubric benchmark (3 per mode, mixing core domain & genuinely unseen prompts)
BENCHMARK_SUITE = [
    {
        "mode": "Explain Concept",
        "prompt": "Explain the concept: Artificial Neuron (Perceptron)",
        "expected_concepts": [
            ("binary", "linear", "single-layer", "single layer"),
            ("weight", "w"),
            ("bias", "b", "threshold"),
            ("activation", "step", "hyperplane"),
        ],
        "forbidden_terms": ["hidden layer with", "two layers: 1. input layer 2. hidden layer"],
    },
    {
        "mode": "Explain Concept",
        "prompt": "Explain the concept: Self-Attention Mechanism",
        "expected_concepts": [
            ("query", "q"),
            ("key", "k"),
            ("value", "v"),
            ("softmax",),
            ("sqrt", "d_k", "scale"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Explain Concept",
        "prompt": "Explain the concept: GELU Activation Function",
        "expected_concepts": [
            ("gaussian", "cdf", "normal"),
            ("smooth", "non-linear", "nonlinear"),
            ("transformer", "bert", "gpt", "relu"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Answer Question",
        "prompt": "Answer the question: What is the difference between L1 and L2 regularization in terms of geometry, sparsity, and optimization?",
        "expected_concepts": [
            ("absolute", "|w|", "lasso"),
            ("square", "w^2", "ridge", "weight decay"),
            ("sparse", "sparsity", "zero"),
            ("diamond", "corner", "sphere", "circle"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Answer Question",
        "prompt": "Answer the question: Why do Transformers scale dot-product attention by 1/sqrt(d_k), and what happens without scaling?",
        "expected_concepts": [
            ("variance", "magnitude", "grow", "large"),
            ("softmax",),
            ("vanishing", "small gradient", "saturate"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Answer Question",
        "prompt": "Answer the question: How does RMSNorm differ from standard Layer Normalization in modern LLMs?",
        "expected_concepts": [
            ("root mean square", "root-mean-square", "rms"),
            ("mean", "centering", "re-center"),
            ("variance", "squared"),
            ("efficien", "faster", "compute", "overhead"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Generate Example",
        "prompt": "Generate a worked example: Perform one forward and backward pass for a single linear neuron with Mean Squared Error (MSE) loss.",
        "expected_concepts": [
            ("forward",),
            ("backward", "gradient"),
            ("update", "new"),
            ("loss", "mse"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Generate Example",
        "prompt": "Generate a worked example: Compute the Softmax probabilities and Cross-Entropy loss for logits [2.0, 1.0, 0.1] when class 0 is true.",
        "expected_concepts": [
            ("7.389", "7.39", "e^2", "e^{2"),
            ("0.659", "0.66"),
            ("0.417", "0.42", "-ln", "-log"),
        ],
        "forbidden_terms": [],
    },
    {
        "mode": "Generate Example",
        "prompt": "Generate a worked example: Evaluate tanh(0.0) and its derivative, and compute one gradient descent step for a single neuron y_hat = tanh(w*x) with x=1.0, w=0.0, target y=1.0, lr=0.1, and MSE loss 0.5*(y_hat - y)^2.",
        "expected_concepts": [
            ("0.0", "0"),
            ("1.0", "1"),
            ("0.1",),
        ],
        "forbidden_terms": [],
    },
]


def load_quantized_model(model_path: str):
    """Load a local 4-bit NF4 model and tokenizer offline."""
    use_cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {
        "device_map": {"": 0} if use_cuda else "auto",
        "local_files_only": True,
    }
    if use_cuda:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.float32

    if hasattr(PreTrainedModel, "set_use_kernels"):
        load_kwargs["use_kernels"] = False

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def compute_token_classification_metrics(model, tokenizer, val_records: list[dict]) -> dict:
    """Compute assistant-token loss, perplexity, top-1/top-5 accuracy, macro precision/recall/F1."""
    total_nll = 0.0
    total_tokens = 0
    top1_correct = 0
    top5_correct = 0

    tp: Counter[int] = Counter()
    fp: Counter[int] = Counter()
    fn: Counter[int] = Counter()
    support_tokens: set[int] = set()

    with torch.inference_mode():
        for rec in val_records:
            msgs = rec["messages"]
            prompt_text = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
            full_inputs = tokenizer(
                full_text, return_tensors="pt", truncation=True, max_length=512
            ).to(model.device)

            input_ids = full_inputs["input_ids"]
            labels = input_ids.clone()
            prompt_len = min(prompt_ids.shape[1], labels.shape[1])
            labels[:, :prompt_len] = -100

            outputs = model(**full_inputs, labels=labels)
            logits = outputs.logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            mask = shift_labels != -100
            active_count = int(mask.sum().item())
            if active_count <= 0:
                continue

            total_nll += float(outputs.loss.item()) * active_count
            total_tokens += active_count

            active_logits = logits[mask]
            active_targets = shift_labels[mask]

            preds = active_logits.argmax(dim=-1)
            top1_correct += int((preds == active_targets).sum().item())

            top5 = active_logits.topk(5, dim=-1).indices
            top5_correct += int((top5 == active_targets.unsqueeze(-1)).any(dim=-1).sum().item())

            for p, t in zip(preds.tolist(), active_targets.tolist()):
                support_tokens.add(t)
                if p == t:
                    tp[t] += 1
                else:
                    fp[p] += 1
                    fn[t] += 1

    precisions, recalls, f1s = [], [], []
    for tok_id in support_tokens:
        t_tp = tp[tok_id]
        t_fp = fp[tok_id]
        t_fn = fn[tok_id]
        p = t_tp / (t_tp + t_fp) if (t_tp + t_fp) > 0 else 0.0
        r = t_tp / (t_tp + t_fn) if (t_tp + t_fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    avg_loss = total_nll / max(total_tokens, 1)
    n_cls = max(len(support_tokens), 1)
    return {
        "val_assistant_loss": round(avg_loss, 4),
        "val_perplexity": round(math.exp(avg_loss), 4),
        "val_assistant_tokens": total_tokens,
        "token_top1_accuracy": round(top1_correct / max(total_tokens, 1), 4),
        "token_top5_accuracy": round(top5_correct / max(total_tokens, 1), 4),
        "token_macro_precision": round(sum(precisions) / n_cls, 4),
        "token_macro_recall": round(sum(recalls) / n_cls, 4),
        "token_macro_f1": round(sum(f1s) / n_cls, 4),
        "unique_target_tokens": len(support_tokens),
    }


def score_response(item: dict, text: str) -> dict:
    """Compute concept recall, precision (penalizing forbidden hallucinations), and F1."""
    lower = text.lower()
    matched = 0
    for group in item["expected_concepts"]:
        if any(alias in lower for alias in group):
            matched += 1

    forbidden_hits = sum(1 for term in item["forbidden_terms"] if term in lower)
    total_expected = len(item["expected_concepts"])
    recall = matched / max(total_expected, 1)
    predicted_claims = matched + forbidden_hits
    precision = matched / predicted_claims if predicted_claims > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    has_structure = ("###" in text or "**" in text) and len(text.split()) >= 25
    return {
        "concepts_matched": matched,
        "concepts_expected": total_expected,
        "forbidden_hits": forbidden_hits,
        "concept_precision": round(precision, 4),
        "concept_recall": round(recall, 4),
        "concept_f1": round(f1, 4),
        "structure_pass": has_structure,
    }


def evaluate_rubric_suite(model, tokenizer) -> tuple[list[dict], dict]:
    """Generate responses on the 9-prompt rubric suite and aggregate metrics."""
    samples: list[dict] = []
    for item in BENCHMARK_SUITE:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.15,
                max_new_tokens=320,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        elapsed = time.perf_counter() - t0
        gen_tokens = output_ids[0][input_len:]
        num_tokens = int(gen_tokens.shape[0])
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        rubric = score_response(item, text)

        samples.append(
            {
                "mode": item["mode"],
                "prompt": item["prompt"],
                "response": text,
                "generated_tokens": num_tokens,
                "latency_sec": round(elapsed, 2),
                "tokens_per_sec": round(num_tokens / max(elapsed, 1e-6), 2),
                **rubric,
            }
        )

    n = len(samples)
    summary = {
        "rubric_avg_precision": round(sum(s["concept_precision"] for s in samples) / n, 4),
        "rubric_avg_recall": round(sum(s["concept_recall"] for s in samples) / n, 4),
        "rubric_avg_f1": round(sum(s["concept_f1"] for s in samples) / n, 4),
        "structure_accuracy": round(sum(1 for s in samples if s["structure_pass"]) / n, 4),
        "avg_latency_sec": round(sum(s["latency_sec"] for s in samples) / n, 2),
        "avg_tokens_per_sec": round(sum(s["tokens_per_sec"] for s in samples) / n, 2),
    }
    return samples, summary


def write_markdown_report(payload: dict) -> None:
    """Write eval_report.md with Accuracy, Precision, Recall, F1, Perplexity & Latency."""
    bt = payload["base_token_metrics"]
    ft = payload["finetuned_token_metrics"]
    br = payload["base_rubric_summary"]
    fr = payload["finetuned_rubric_summary"]
    mode_label = payload["finetuned_source"]

    lines = [
        "# Offline A/B Evaluation Report: Accuracy, Precision, Recall, F1 & Latency",
        "",
        f"**Fine-Tuned Inference Mode:** `{mode_label}`",
        "",
        "## 1. Validation Token-Level Metrics (`val.jsonl` — Assistant Tokens Only)",
        "",
        "| Metric | Base (`Qwen2.5-1.5B-Instruct`) | Fine-Tuned Tutor | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Validation Loss** | {bt['val_assistant_loss']:.4f} | **{ft['val_assistant_loss']:.4f}** | `{ft['val_assistant_loss'] - bt['val_assistant_loss']:+.4f}` |",
        f"| **Validation Perplexity** | {bt['val_perplexity']:.2f} | **{ft['val_perplexity']:.2f}** | `{((ft['val_perplexity'] - bt['val_perplexity']) / bt['val_perplexity']) * 100:+.1f}%` |",
        f"| **Top-1 Next-Token Accuracy** | {bt['token_top1_accuracy']*100:.2f}% | **{ft['token_top1_accuracy']*100:.2f}%** | `{(ft['token_top1_accuracy'] - bt['token_top1_accuracy'])*100:+.2f} pp` |",
        f"| **Top-5 Next-Token Accuracy** | {bt['token_top5_accuracy']*100:.2f}% | **{ft['token_top5_accuracy']*100:.2f}%** | `{(ft['token_top5_accuracy'] - bt['token_top5_accuracy'])*100:+.2f} pp` |",
        f"| **Macro Token Precision** | {bt['token_macro_precision']*100:.2f}% | **{ft['token_macro_precision']*100:.2f}%** | `{(ft['token_macro_precision'] - bt['token_macro_precision'])*100:+.2f} pp` |",
        f"| **Macro Token Recall** | {bt['token_macro_recall']*100:.2f}% | **{ft['token_macro_recall']*100:.2f}%** | `{(ft['token_macro_recall'] - bt['token_macro_recall'])*100:+.2f} pp` |",
        f"| **Macro Token F1** | {bt['token_macro_f1']*100:.2f}% | **{ft['token_macro_f1']*100:.2f}%** | `{(ft['token_macro_f1'] - bt['token_macro_f1'])*100:+.2f} pp` |",
        "",
        "## 2. 9-Prompt Subject Tutor Rubric Benchmark (3 per Mode)",
        "",
        "| Metric | Base Model | Fine-Tuned Tutor | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Concept Precision** | {br['rubric_avg_precision']*100:.1f}% | **{fr['rubric_avg_precision']*100:.1f}%** | `{(fr['rubric_avg_precision'] - br['rubric_avg_precision'])*100:+.1f} pp` |",
        f"| **Concept Recall** | {br['rubric_avg_recall']*100:.1f}% | **{fr['rubric_avg_recall']*100:.1f}%** | `{(fr['rubric_avg_recall'] - br['rubric_avg_recall'])*100:+.1f} pp` |",
        f"| **Concept F1-Score** | {br['rubric_avg_f1']*100:.1f}% | **{fr['rubric_avg_f1']*100:.1f}%** | `{(fr['rubric_avg_f1'] - br['rubric_avg_f1'])*100:+.1f} pp` |",
        f"| **Tutor Structure Accuracy** | {br['structure_accuracy']*100:.1f}% | **{fr['structure_accuracy']*100:.1f}%** | `{(fr['structure_accuracy'] - br['structure_accuracy'])*100:+.1f} pp` |",
        f"| **Avg Response Latency (s)** | {br['avg_latency_sec']:.2f}s | **{fr['avg_latency_sec']:.2f}s** | `{fr['avg_latency_sec'] - br['avg_latency_sec']:+.2f}s` |",
        f"| **Throughput (tokens/s)** | {br['avg_tokens_per_sec']:.2f} | **{fr['avg_tokens_per_sec']:.2f}** | `{fr['avg_tokens_per_sec'] - br['avg_tokens_per_sec']:+.2f}` |",
        "",
        "## 3. Side-by-Side Generation Samples",
        "",
    ]

    for b, f in zip(payload["base_samples"], payload["finetuned_samples"]):
        lines.extend(
            [
                f"### [{f['mode']}] `{f['prompt']}`",
                f"- **Base:** P={b['concept_precision']:.2f}, R={b['concept_recall']:.2f}, F1={b['concept_f1']:.2f}, {b['latency_sec']}s ({b['generated_tokens']} tok)",
                f"- **Fine-Tuned:** P={f['concept_precision']:.2f}, R={f['concept_recall']:.2f}, F1={f['concept_f1']:.2f}, {f['latency_sec']}s ({f['generated_tokens']} tok)",
                "",
                "<details><summary>Compare Full Responses</summary>",
                "",
                "**Base Model:**",
                b["response"],
                "",
                "**Fine-Tuned Tutor:**",
                f["response"],
                "",
                "</details>",
                "",
            ]
        )

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if not VAL_PATH.exists():
        raise FileNotFoundError("val.jsonl not found. Run `python validate_data.py` first.")
    if not ADAPTER_DIR.exists() and not MERGED_DIR.exists():
        raise FileNotFoundError("Neither lora_adapter nor merged_model found. Run `python train.py` first.")

    val_records = [
        json.loads(line)
        for line in VAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print("Evaluating BASE model (4-bit NF4)...", flush=True)
    base_model, tokenizer = load_quantized_model(MODEL_ID)
    base_token_metrics = compute_token_classification_metrics(base_model, tokenizer, val_records)
    base_samples, base_rubric_summary = evaluate_rubric_suite(base_model, tokenizer)

    if MERGED_DIR.exists():
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Evaluating MERGED 4-bit fine-tuned model (./merged_model)...", flush=True)
        ft_model, tokenizer = load_quantized_model(str(MERGED_DIR))
        ft_source = "./merged_model (4-bit NF4 merged)"
    else:
        print("Attaching ./lora_adapter and evaluating FINE-TUNED model...", flush=True)
        ft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        ft_model.config.use_cache = True
        ft_model.eval()
        ft_source = "./lora_adapter (4-bit NF4 unmerged)"

    ft_token_metrics = compute_token_classification_metrics(ft_model, tokenizer, val_records)
    ft_samples, ft_rubric_summary = evaluate_rubric_suite(ft_model, tokenizer)

    payload = {
        "model_id": MODEL_ID,
        "finetuned_source": ft_source,
        "base_token_metrics": base_token_metrics,
        "finetuned_token_metrics": ft_token_metrics,
        "base_rubric_summary": base_rubric_summary,
        "finetuned_rubric_summary": ft_rubric_summary,
        "base_samples": base_samples,
        "finetuned_samples": ft_samples,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload)

    print("\nEvaluation complete!")
    print(
        f"  Base      -> loss={base_token_metrics['val_assistant_loss']:.4f}, PPL={base_token_metrics['val_perplexity']:.2f}, "
        f"Acc={base_token_metrics['token_top1_accuracy']*100:.2f}%, MacroF1={base_token_metrics['token_macro_f1']*100:.2f}%, "
        f"RubricF1={base_rubric_summary['rubric_avg_f1']*100:.1f}%, Latency={base_rubric_summary['avg_latency_sec']}s ({base_rubric_summary['avg_tokens_per_sec']} tok/s)"
    )
    print(
        f"  FineTuned -> loss={ft_token_metrics['val_assistant_loss']:.4f}, PPL={ft_token_metrics['val_perplexity']:.2f}, "
        f"Acc={ft_token_metrics['token_top1_accuracy']*100:.2f}%, MacroF1={ft_token_metrics['token_macro_f1']*100:.2f}%, "
        f"RubricF1={ft_rubric_summary['rubric_avg_f1']*100:.1f}%, Latency={ft_rubric_summary['avg_latency_sec']}s ({ft_rubric_summary['avg_tokens_per_sec']} tok/s)"
    )
    print(f"  Saved report : {REPORT_MD.resolve()}")
    print(f"  Saved JSON   : {REPORT_JSON.resolve()}")


if __name__ == "__main__":
    main()
