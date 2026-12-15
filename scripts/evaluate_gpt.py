"""Evaluate a saved NEXUS GPT checkpoint on a local text dataset."""

from __future__ import annotations

import argparse
import json

import torch

from llm.checkpoints import load_checkpoint
from llm.evaluation import evaluate_tokens
from llm.tokenizer import ByteTokenizer
from llm.training.data import load_token_ids, split_token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="llm/checkpoints/tiny_gpt.pt")
    parser.add_argument("--dataset", default="datasets/sample_corpus.txt")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    token_ids = load_token_ids(args.dataset, ByteTokenizer())
    _, validation_tokens = split_token_ids(token_ids, args.validation_fraction)
    result = evaluate_tokens(model, validation_tokens, torch.device(device))
    print(
        json.dumps(
            {
                "checkpoint_step": checkpoint.get("step", 0),
                "validation_loss": result.loss,
                "perplexity": result.perplexity,
                "evaluated_tokens": result.token_count,
                "device": device,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
