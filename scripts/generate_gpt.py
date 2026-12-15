"""Generate text from a trained NEXUS GPT checkpoint (byte or BPE tokenizer)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llm.checkpoints import load_checkpoint
from llm.inference import generate
from llm.tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="llm/checkpoints/tiny_gpt.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    tokenizer = load_tokenizer(
        str(checkpoint.get("tokenizer_name", "")),
        checkpoint.get("tokenizer_path"),
        project_root=PROJECT_ROOT,
    )
    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    if prompt_ids.size(1) == 0:
        parser.error("Prompt must not be empty.")
    for index in range(args.samples):
        output = generate(
            model,
            prompt_ids.to(device),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=min(args.top_k, model.config.vocab_size) if args.top_k else None,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stop_token_id=getattr(tokenizer, "eos_id", None),
        )
        if args.samples > 1:
            print(f"--- sample {index + 1} ---")
        print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
