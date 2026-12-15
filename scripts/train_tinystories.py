"""Train the NEXUS GPT on TinyStories binary token files (see prepare_tinystories).

Checkpoints after every evaluation, so training can be stopped any time and
continued with --resume. Create the file named by --stop-file (default
llm/checkpoints/STOP) to stop cleanly after the next evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from llm.checkpoints import load_checkpoint
from llm.inference import generate
from llm.model import GPTConfig, GPTLanguageModel
from llm.tokenizer import BPETokenizer
from llm.training.binary_data import load_binary_tokens
from llm.training.config import TrainingConfig
from llm.training.loop import train_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path.home() / "nexus-data" / "tinystories"
SAMPLE_PROMPT = "Once upon a time"


def sample(model: GPTLanguageModel, tokenizer: BPETokenizer, device: str, tokens: int = 120) -> str:
    prompt = torch.tensor([tokenizer.encode(SAMPLE_PROMPT)], device=device)
    output = generate(model, prompt, max_new_tokens=tokens, temperature=0.8, top_k=50,
                      stop_token_id=tokenizer.eos_id)
    return tokenizer.decode(output[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tokenizer", default="llm/tokenizer/assets/tinystories-bpe-4096.json")
    parser.add_argument("--model-config", default="configs/tinystories_model.json")
    parser.add_argument("--training-config", default="configs/tinystories_training.json")
    parser.add_argument("--checkpoint", default="llm/checkpoints/tinystories.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-file", default="llm/checkpoints/STOP")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BPETokenizer.load(args.tokenizer)
    train_tokens = load_binary_tokens(args.data_dir / "train.bin")
    valid_tokens = load_binary_tokens(args.data_dir / "valid.bin")
    config = TrainingConfig.from_json(args.training_config)
    if args.max_steps is not None:
        warmup = min(config.warmup_steps, max(0, args.max_steps // 10))
        config = TrainingConfig(
            **(config.to_dict() | {"max_steps": args.max_steps, "warmup_steps": warmup})
        )

    resume_state = None
    if args.resume:
        model, resume_state = load_checkpoint(args.checkpoint, device)
        print(f"Resuming from step {resume_state['step']}", flush=True)
    else:
        model_config = GPTConfig.from_json(args.model_config)
        if model_config.vocab_size != tokenizer.vocab_size:
            parser.error(f"vocab_size must equal the tokenizer's {tokenizer.vocab_size}.")
        torch.manual_seed(config.seed)
        model = GPTLanguageModel(model_config)

    tokens_per_step = config.batch_size * model.config.max_seq_len * config.gradient_accumulation_steps
    print(f"Device {device} | {model.num_parameters():,} params | "
          f"{train_tokens.shape[0]:,} train tokens | {tokens_per_step:,} tokens/step | "
          f"{config.max_steps:,} steps = {tokens_per_step * config.max_steps / 1e6:,.0f}M tokens",
          flush=True)

    stop_file = Path(args.stop_file)
    stop_file.unlink(missing_ok=True)
    metrics_path = Path(args.checkpoint).with_suffix(".metrics.jsonl")
    started = time.perf_counter()

    def progress(record: dict) -> None:
        elapsed = time.perf_counter() - started
        print(f"step {record['step']:>6} | train {record['train_loss']:.4f} | "
              f"val {record['validation_loss']:.4f} | lr {record['learning_rate']:.2e} | "
              f"{record['tokens_per_second']:,.0f} tok/s | {elapsed / 60:.1f} min", flush=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    tokenizer_path = Path(args.tokenizer).resolve()
    try:
        tokenizer_ref = tokenizer_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        tokenizer_ref = str(tokenizer_path)
    history = train_model(
        model, train_tokens, valid_tokens, config, device=device,
        checkpoint_path=args.checkpoint, progress_callback=progress,
        resume_state=resume_state, tokenizer_name=tokenizer.name,
        checkpoint_extra={"tokenizer_path": tokenizer_ref},
        dataset_info={"name": "TinyStoriesV2-GPT4", "license": "CDLA-Sharing-1.0",
                      "train_tokens": int(train_tokens.shape[0]),
                      "valid_tokens": int(valid_tokens.shape[0])},
        should_stop=stop_file.exists,
    )
    if history:
        print(json.dumps(history[-1], indent=2))
    print("\nSample:\n" + sample(model, tokenizer, device))


if __name__ == "__main__":
    main()
