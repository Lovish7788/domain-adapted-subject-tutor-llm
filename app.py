"""Interactive 3-mode offline Gradio demo with merged 4-bit fast path & streaming."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from threading import Thread

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
for _no_proxy_var in ("NO_PROXY", "no_proxy"):
    _existing = os.environ.get(_no_proxy_var, "")
    _items = [x.strip() for x in _existing.split(",") if x.strip()]
    for _host in ("127.0.0.1", "localhost"):
        if _host not in _items:
            _items.append(_host)
    os.environ[_no_proxy_var] = ",".join(_items)

import gradio as gr
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    TextIteratorStreamer,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path("./lora_adapter")
MERGED_DIR = Path("./merged_model")

SYSTEM_PROMPT = (
    "You are an expert subject tutor. Provide clear, structured explanations, "
    "accurate answers, and step-by-step worked examples."
)

MODE_PREFIXES = {
    "Explain Concept": "Explain the concept: ",
    "Answer Question": "Answer the question: ",
    "Generate Example": "Generate a worked example: ",
}

EXAMPLES = [
    ["Explain Concept", "Backpropagation"],
    ["Explain Concept", "Self-Attention Mechanism"],
    ["Answer Question", "Why do deep neural networks suffer from vanishing gradients, and how do ReLU and residual connections help?"],
    ["Answer Question", "What is the difference between L1 and L2 regularization in terms of geometry, sparsity, and optimization?"],
    ["Generate Example", "Perform one forward and backward pass for a single linear neuron with Mean Squared Error (MSE) loss."],
    ["Generate Example", "Compute the Softmax probabilities and Cross-Entropy loss for logits [2.0, 1.0, 0.1] when class 0 is true."],
]


def load_tutor_model():
    """Load merged 4-bit model for fastest inference, or fall back to base + LoRA adapter."""
    use_cuda = torch.cuda.is_available()
    load_kwargs: dict = {
        "device_map": {"": 0} if use_cuda else "auto",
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

    if MERGED_DIR.exists():
        print(f"Loading merged 4-bit model from {MERGED_DIR}...")
        tokenizer = AutoTokenizer.from_pretrained(str(MERGED_DIR), local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            str(MERGED_DIR), local_files_only=True, **load_kwargs
        )
        model.config.use_cache = True
        model.eval()
        return model, tokenizer

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Neither {MERGED_DIR.resolve()} nor {ADAPTER_DIR.resolve()} found. Run `python train.py` first."
        )

    print("Loading base model + LoRA adapter...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, local_files_only=True, **load_kwargs
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


MODEL, TOKENIZER = load_tutor_model()
print("Tutor model ready.")


def build_user_prompt(task_mode: str, user_input: str) -> str:
    """Prepend the selected mode prefix unless already present."""
    prefix = MODE_PREFIXES.get(task_mode, "Explain the concept: ")
    cleaned = user_input.strip()
    if cleaned.lower().startswith(prefix.strip().lower()):
        return cleaned
    return f"{prefix}{cleaned}"


def generate_tutor_response(
    task_mode: str,
    topic_or_question: str,
    max_new_tokens: int = 320,
    temperature: float = 0.2,
):
    """Stream an academic tutor response live token-by-token."""
    if not topic_or_question or not topic_or_question.strip():
        yield "Please enter a Computer Science / Neural Networks topic or question."
        return

    user_prompt = build_user_prompt(task_mode, topic_or_question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    formatted_prompt = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = TOKENIZER(formatted_prompt, return_tensors="pt").to(MODEL.device)

    streamer = TextIteratorStreamer(
        TOKENIZER, skip_prompt=True, skip_special_tokens=True
    )
    gen_kwargs: dict = {
        **inputs,
        "streamer": streamer,
        "repetition_penalty": 1.15,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": TOKENIZER.pad_token_id,
        "eos_token_id": TOKENIZER.eos_token_id,
        "use_cache": True,
    }
    temp = float(temperature)
    if temp > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temp
        gen_kwargs["top_p"] = 0.9
    else:
        gen_kwargs["do_sample"] = False

    def _run_generate():
        with torch.inference_mode():
            MODEL.generate(**gen_kwargs)

    worker = Thread(target=_run_generate, daemon=True)
    worker.start()

    accumulated = ""
    for chunk in streamer:
        accumulated += chunk
        yield accumulated

    worker.join(timeout=1.0)
    if not accumulated.strip():
        yield "No response generated."


def create_demo() -> gr.Blocks:
    """Create the 3-mode streaming Gradio Blocks application."""
    with gr.Blocks(title="Domain-Adapted Subject Tutor LLM") as demo:
        gr.Markdown(
            "# Domain-Adapted Subject Tutor LLM\n"
            "Local offline **Qwen2.5-1.5B-Instruct** fine-tuned with **4-bit NF4 QLoRA** "
            "on Computer Science & Neural Networks fundamentals (with live streaming)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                task_mode = gr.Radio(
                    choices=["Explain Concept", "Answer Question", "Generate Example"],
                    value="Explain Concept",
                    label="Task Mode",
                )
                user_input = gr.Textbox(
                    lines=4,
                    label="Topic or Question",
                    placeholder="e.g., Backpropagation, Why use LayerNorm in Transformers?, or Solve XOR in PyTorch...",
                )
                with gr.Accordion("Generation Settings", open=False):
                    max_tokens_slider = gr.Slider(
                        minimum=150,
                        maximum=800,
                        value=320,
                        step=50,
                        label="Max New Tokens",
                    )
                    temp_slider = gr.Slider(
                        minimum=0.0,
                        maximum=0.8,
                        value=0.2,
                        step=0.05,
                        label="Temperature (0 = Greedy)",
                    )
                submit_btn = gr.Button("Ask Tutor", variant="primary")

            with gr.Column(scale=2):
                output_box = gr.Markdown(
                    label="Tutor Response",
                    latex_delimiters=[
                        {"left": "$$", "right": "$$", "display": True},
                        {"left": "$", "right": "$", "display": False},
                        {"left": "\\[", "right": "\\]", "display": True},
                        {"left": "\\(", "right": "\\)", "display": False},
                    ],
                )

        gr.Examples(
            examples=EXAMPLES,
            inputs=[task_mode, user_input],
            outputs=output_box,
            fn=generate_tutor_response,
            cache_examples=False,
            label="Quick Example Prompts (2 per mode)",
        )

        submit_btn.click(
            fn=generate_tutor_response,
            inputs=[task_mode, user_input, max_tokens_slider, temp_slider],
            outputs=output_box,
        )
        user_input.submit(
            fn=generate_tutor_response,
            inputs=[task_mode, user_input, max_tokens_slider, temp_slider],
            outputs=output_box,
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the 3-mode Subject Tutor Gradio app.")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    args = parser.parse_args()

    demo = create_demo()
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=False)


if __name__ == "__main__":
    main()
