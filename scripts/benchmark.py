"""Benchmark KV-cached decoding and compare GPT-2-style vs LLaMA-style training.

Writes a JSON report (default ``docs/benchmark_results.json``) and prints a
Markdown summary. All numbers are measured on the current machine.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from llm.evaluation import evaluate_tokens
from llm.inference import generate
from llm.model import GPTConfig, GPTLanguageModel
from llm.tokenizer import ByteTokenizer
from llm.training.config import TrainingConfig
from llm.training.data import load_token_ids, split_token_ids
from llm.training.loop import train_model


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_decoding(device: torch.device, new_tokens: int, repeats: int) -> dict:
    torch.manual_seed(0)
    config = GPTConfig(
        vocab_size=256, max_seq_len=1024, n_layers=6, n_heads=8, d_model=384,
        d_ff=1024, dropout=0.0, norm="rmsnorm", mlp="swiglu", position="rope",
        tie_embeddings=True, bias=False,
    )
    model = GPTLanguageModel(config).to(device).eval()
    prompt = torch.tensor([ByteTokenizer().encode("NEXUS AI benchmark: ")], device=device)
    results: dict[str, float] = {}
    for use_cache in (False, True):
        generate(model, prompt, max_new_tokens=8, top_k=1, use_cache=use_cache)  # warm-up
        timings = []
        for _ in range(repeats):
            _sync(device)
            started = time.perf_counter()
            generate(model, prompt, max_new_tokens=new_tokens, top_k=1, use_cache=use_cache)
            _sync(device)
            timings.append(time.perf_counter() - started)
        best = min(timings)
        results["cached" if use_cache else "uncached"] = new_tokens / best
    return {
        "model_parameters": model.num_parameters(),
        "new_tokens": new_tokens,
        "uncached_tokens_per_second": round(results["uncached"], 1),
        "cached_tokens_per_second": round(results["cached"], 1),
        "speedup": round(results["cached"] / results["uncached"], 2),
    }


def compare_architectures(device: torch.device, dataset: str, steps: int) -> list[dict]:
    tokens = load_token_ids(dataset)
    base = TrainingConfig.from_json("configs/training.json")
    config = TrainingConfig(**(base.to_dict() | {"max_steps": steps,
                                                 "eval_interval": steps}))
    train_tokens, validation_tokens = split_token_ids(tokens, config.validation_fraction)
    rows = []
    for name, path in (("GPT-2 style", "configs/tiny_gpt.json"),
                       ("LLaMA style", "configs/modern_gpt.json")):
        torch.manual_seed(config.seed)
        model = GPTLanguageModel(GPTConfig.from_json(path))
        _sync(device)
        started = time.perf_counter()
        history = train_model(model, train_tokens, validation_tokens, config, device=device)
        _sync(device)
        elapsed = time.perf_counter() - started
        validation = evaluate_tokens(model, validation_tokens, device)
        rows.append({
            "architecture": name,
            "config": path,
            "parameters": model.num_parameters(),
            "steps": steps,
            "train_seconds": round(elapsed, 2),
            "tokens_per_second": round(history[-1]["tokens_per_second"], 1),
            "validation_loss": round(validation.loss, 4),
            "validation_perplexity": round(validation.perplexity, 3),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--dataset", default="datasets/sample_corpus.txt")
    parser.add_argument("--output", default="docs/benchmark_results.json")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    report = {
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda" else platform.processor() or "cpu",
            "torch": str(torch.__version__),
            "python": platform.python_version(),
        },
        "decoding": [
            {"device": str(d), **benchmark_decoding(d, args.new_tokens, args.repeats)}
            for d in dict.fromkeys([torch.device("cpu"), device])
        ],
        "architectures": compare_architectures(device, args.dataset, args.train_steps),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"## Benchmarks ({report['environment']['device_name']})\n")
    print("| Decode device | Params | New tokens | Uncached tok/s | KV-cached tok/s | Speedup |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in report["decoding"]:
        print(f"| {row['device']} | {row['model_parameters']:,} | {row['new_tokens']} | "
              f"{row['uncached_tokens_per_second']:,} | {row['cached_tokens_per_second']:,} | "
              f"**{row['speedup']}x** |")
    print()
    print("| Architecture | Params | Steps | Val loss | Val PPL | Train tok/s |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in report["architectures"]:
        print(f"| {row['architecture']} | {row['parameters']:,} | {row['steps']} | "
              f"{row['validation_loss']} | {row['validation_perplexity']} | "
              f"{row['tokens_per_second']:,} |")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
