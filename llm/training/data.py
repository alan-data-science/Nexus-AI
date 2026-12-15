"""Text loading and deterministic train/validation data splitting."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from llm.tokenizer import ByteTokenizer


def load_token_ids(path: str | Path, tokenizer: ByteTokenizer | None = None) -> Tensor:
    """Read a UTF-8 text file and return its encoded token IDs."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {data_path}")
    text = data_path.read_text(encoding="utf-8")
    token_ids = (tokenizer or ByteTokenizer()).encode(text)
    if len(token_ids) < 2:
        raise ValueError("Dataset must contain at least two UTF-8 bytes.")
    return torch.tensor(token_ids, dtype=torch.long)


def split_token_ids(
    token_ids: Tensor, validation_fraction: float = 0.1
) -> tuple[Tensor, Tensor]:
    """Split an ordered token stream into non-overlapping train and validation parts."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    split_at = int(token_ids.numel() * (1.0 - validation_fraction))
    if split_at < 1 or split_at >= token_ids.numel():
        raise ValueError("Dataset is too small to create train and validation splits.")
    return token_ids[:split_at], token_ids[split_at:]
