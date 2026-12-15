"""Safe checkpoint persistence for the NEXUS educational model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from llm.model import GPTConfig, GPTLanguageModel


def save_checkpoint(
    path: str | Path,
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    history: list[dict[str, int | float]] | None = None,
    tokenizer_name: str = "utf8-byte-v1",
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomically save model configuration, weights, and optional training state."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    payload: dict[str, Any] = {
        "format_version": 1,
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": step,
        "history": history or [],
        "tokenizer_name": tokenizer_name,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        reserved = set(payload) | {"optimizer_state_dict"}
        if reserved & set(extra):
            raise ValueError("extra checkpoint keys must not overwrite core fields.")
        payload.update(extra)

    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[GPTLanguageModel, dict[str, Any]]:
    """Load a model checkpoint containing only tensors and primitive metadata."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("Unsupported or malformed NEXUS checkpoint.")
    config_data = payload.get("model_config")
    state_dict = payload.get("model_state_dict")
    if not isinstance(config_data, dict) or not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing model configuration or weights.")
    model = GPTLanguageModel(GPTConfig(**config_data))
    model.load_state_dict(state_dict)
    model.to(device)
    return model, payload
