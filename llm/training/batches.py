"""Random next-token training batches from tensors or memory-mapped arrays."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

TokenSource = Tensor | np.ndarray


def token_count(token_ids: TokenSource) -> int:
    """Number of tokens in a 1-D tensor or NumPy/memmap array."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be one-dimensional.")
    return int(token_ids.numel() if isinstance(token_ids, Tensor) else token_ids.shape[0])


def get_batch(
    token_ids: TokenSource,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Sample aligned input and next-token target sequences."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if batch_size <= 0 or block_size <= 0:
        raise ValueError("batch_size and block_size must be greater than zero.")
    length = token_count(token_ids)
    if length <= block_size:
        raise ValueError("Token split must contain more tokens than block_size.")

    # Draw offsets from torch's RNG so seeding and resume stay reproducible.
    starts = torch.randint(length - block_size, (batch_size,)).tolist()
    if isinstance(token_ids, Tensor):
        windows = torch.stack([token_ids[i : i + block_size + 1] for i in starts])
    else:
        windows = torch.from_numpy(
            np.stack([token_ids[i : i + block_size + 1] for i in starts]).astype(np.int64)
        )
    inputs, targets = windows[:, :-1], windows[:, 1:]
    if device.type == "cuda":
        return (
            inputs.pin_memory().to(device, non_blocking=True),
            targets.pin_memory().to(device, non_blocking=True),
        )
    return inputs.to(device), targets.to(device)
