"""Human-readable summaries ("model cards") of saved NEXUS checkpoints."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch


def describe_checkpoint(path: str | Path) -> dict[str, Any]:
    """Summarize architecture, size, tokenizer, and training results.

    Results are cached per file version, so the API reads a checkpoint again
    only after it changes.
    """
    checkpoint = Path(path)
    stat = checkpoint.stat()
    return dict(_describe(str(checkpoint.resolve()), stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=8)
def _describe(path: str, _mtime_ns: int, size: int) -> tuple[tuple[str, Any], ...]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("model_config", {})
    state = payload.get("model_state_dict", {})
    seen: set[int] = set()
    parameters = 0
    for tensor in state.values():
        if tensor.data_ptr() not in seen:  # tied weights are stored once
            seen.add(tensor.data_ptr())
            parameters += tensor.numel()

    modern = [
        label
        for key, value, label in (
            ("position", "rope", "RoPE"),
            ("norm", "rmsnorm", "RMSNorm"),
            ("mlp", "swiglu", "SwiGLU"),
        )
        if config.get(key) == value
    ]
    architecture = (
        f"LLaMA-style ({', '.join(modern)})" if modern else "GPT-2 style (learned positions, LayerNorm, GELU)"
    )
    details: dict[str, Any] = {
        "architecture": architecture,
        "parameters": parameters,
        "layers": config.get("n_layers"),
        "heads": config.get("n_heads"),
        "width": config.get("d_model"),
        "context_tokens": config.get("max_seq_len"),
        "vocab_size": config.get("vocab_size"),
        "tokenizer": payload.get("tokenizer_name", "unknown"),
        "training_steps": payload.get("step", 0),
        "checkpoint_mb": round(size / 2**20, 1),
    }
    history = payload.get("history") or []
    if history:
        validation_loss = float(history[-1].get("validation_loss", float("nan")))
        details["validation_loss"] = round(validation_loss, 4)
        details["validation_perplexity"] = round(math.exp(validation_loss), 2)
    manifest = payload.get("manifest") or {}
    dataset = manifest.get("dataset") or {}
    details["dataset"] = dataset.get("name") or Path(str(dataset.get("path", "sample corpus"))).name
    if manifest:
        details["trained_on"] = manifest.get("device_name")
        details["precision"] = manifest.get("precision")
    return tuple(details.items())
