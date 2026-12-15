"""Train a BPE tokenizer on TinyStories and encode it into binary token files.

Expects TinyStoriesV2-GPT4-{train,valid}.txt (CDLA-Sharing-1.0) in --data-dir.
Download them once with explicit consent:

    python -m scripts.prepare_tinystories --download
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from llm.tokenizer import BPETokenizer
from llm.training.binary_data import encode_to_binary, iter_documents

DEFAULT_DATA_DIR = Path.home() / "nexus-data" / "tinystories"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"


def download(data_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    for name in (VALID_FILE, TRAIN_FILE):
        hf_hub_download(
            "roneneldan/TinyStories", name, repo_type="dataset", local_dir=data_dir
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--tokenizer-out", default="llm/tokenizer/assets/tinystories-bpe-4096.json")
    parser.add_argument("--tokenizer-documents", type=int, default=300_000,
                        help="Stories used to learn BPE merges.")
    parser.add_argument("--max-train-documents", type=int, default=None)
    parser.add_argument("--download", action="store_true",
                        help="Download TinyStoriesV2 (~2.2 GB) from Hugging Face.")
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    if args.download:
        download(data_dir)
    train_text, valid_text = data_dir / TRAIN_FILE, data_dir / VALID_FILE
    for path in (train_text, valid_text):
        if not path.is_file():
            parser.error(f"Missing {path}. Re-run with --download.")

    started = time.perf_counter()
    print(f"Training {args.vocab_size}-token BPE on {args.tokenizer_documents:,} stories...")
    tokenizer = BPETokenizer.train(
        itertools.islice(iter_documents(train_text), args.tokenizer_documents),
        vocab_size=args.vocab_size,
    )
    tokenizer.save(args.tokenizer_out)
    print(f"  saved {args.tokenizer_out} ({time.perf_counter() - started:.0f}s)")

    summary = {"tokenizer": args.tokenizer_out, "vocab_size": tokenizer.vocab_size}
    for split, source, limit in (
        ("valid", valid_text, None),
        ("train", train_text, args.max_train_documents),
    ):
        destination = data_dir / f"{split}.bin"
        split_started = time.perf_counter()

        def report(documents: int, tokens: int, split: str = split) -> None:
            if documents % 200_000 < 4096:
                print(f"  {split}: {documents:,} stories, {tokens:,} tokens", flush=True)

        tokens = encode_to_binary(source, destination, tokenizer,
                                  max_documents=limit, progress=report)
        source_bytes = source.stat().st_size
        summary[split] = {
            "path": str(destination),
            "tokens": tokens,
            "bytes_per_token": round(source_bytes / tokens, 3) if limit is None else None,
            "seconds": round(time.perf_counter() - split_started, 1),
        }
        print(f"  {split}: {tokens:,} tokens -> {destination}")
    (data_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
