"""Train the NEXUS educational GPT on a local UTF-8 text file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from llm.checkpoints import load_checkpoint
from llm.model import GPTConfig, GPTLanguageModel
from llm.tokenizer import ByteTokenizer
from llm.training.config import TrainingConfig
from llm.training.data import load_token_ids, split_token_ids
from llm.training.loop import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/sample_corpus.txt")
    parser.add_argument("--model-config", default="configs/tiny_gpt.json")
    parser.add_argument("--training-config", default="configs/training.json")
    parser.add_argument("--checkpoint", default="llm/checkpoints/tiny_gpt.pt")
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from --checkpoint (model, optimizer, step, RNG state).",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    args = parser.parse_args()

    tokenizer = ByteTokenizer()
    token_ids = load_token_ids(args.dataset, tokenizer)
    training_config = TrainingConfig.from_json(args.training_config)
    if args.max_steps is not None:
        values = training_config.to_dict() | {"max_steps": args.max_steps}
        training_config = TrainingConfig(**values)
    train_tokens, validation_tokens = split_token_ids(
        token_ids, training_config.validation_fraction
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    resume_state = None
    if args.resume:
        model, resume_state = load_checkpoint(args.checkpoint, device)
        print(f"Resuming from step {resume_state.get('step', 0)}")
    else:
        model_config = GPTConfig.from_json(args.model_config)
        if model_config.vocab_size != tokenizer.vocab_size:
            parser.error(
                f"Model vocab_size must be {tokenizer.vocab_size} for {tokenizer.name}."
            )
        # Seed before construction so initial weights are reproducible.
        torch.manual_seed(training_config.seed)
        model = GPTLanguageModel(model_config)

    dataset_path = Path(args.dataset)
    dataset_info = {
        "path": dataset_path.as_posix(),
        "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "tokens": int(token_ids.numel()),
    }
    print(f"Device: {device} | parameters: {model.num_parameters():,}")
    history = train_model(
        model,
        train_tokens,
        validation_tokens,
        training_config,
        device=device,
        checkpoint_path=args.checkpoint,
        resume_state=resume_state,
        dataset_info=dataset_info,
        progress_callback=lambda record: print(
            f"step {record['step']:>5} | train {record['train_loss']:.4f} | "
            f"val {record['validation_loss']:.4f} | lr {record['learning_rate']:.2e} | "
            f"{record['tokens_per_second']:,.0f} tok/s"
        ),
    )
    metrics_path = Path(args.checkpoint).with_suffix(".metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Encoded bytes: {token_ids.numel()}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Loss history: {metrics_path}")
    if history:
        print(json.dumps(history[-1], indent=2))


if __name__ == "__main__":
    main()
