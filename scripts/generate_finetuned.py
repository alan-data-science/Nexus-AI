"""Generate text with a locally saved Hugging Face PEFT adapter."""

from __future__ import annotations

import argparse

import torch

from fine_tuning.config import FineTuningConfig
from fine_tuning.model_loading import load_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fine_tuning.json")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Permit download of missing base model/config files.",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens cannot be negative.")
    if args.temperature <= 0 or args.top_k < 1:
        parser.error("Temperature and top-k must be positive.")

    config = FineTuningConfig.from_json(args.config)
    model, tokenizer, device, _ = load_model_and_tokenizer(
        config,
        allow_download=args.allow_model_download,
        adapter_path=args.adapter or config.output_dir,
    )
    messages = [{"role": "user", "content": args.prompt}]
    if getattr(tokenizer, "chat_template", None):
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
    else:
        prompt_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    prompt_ids = prompt_ids.to(device)
    attention_mask = torch.ones_like(prompt_ids)
    model.eval()
    generated = model.generate(
        input_ids=prompt_ids,
        attention_mask=attention_mask,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_k=args.top_k,
        pad_token_id=tokenizer.pad_token_id,
    )
    print(tokenizer.decode(generated[0, prompt_ids.shape[1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
