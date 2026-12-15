"""Next-token loss and perplexity evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from llm.model import GPTLanguageModel


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate next-token evaluation metrics."""

    loss: float
    perplexity: float
    token_count: int


@torch.no_grad()
def evaluate_tokens(
    model: GPTLanguageModel,
    token_ids: Tensor,
    device: torch.device,
) -> EvaluationResult:
    """Compute loss over every next-token target in an ordered token stream."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if token_ids.numel() < 2:
        raise ValueError("Evaluation data must contain at least two tokens.")

    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    block_size = model.config.max_seq_len
    try:
        for start in range(0, token_ids.numel() - 1, block_size):
            segment = token_ids[start : start + block_size + 1]
            if segment.numel() < 2:
                continue
            inputs = segment[:-1].unsqueeze(0).to(device)
            targets = segment[1:].to(device)
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets)
            count = targets.numel()
            weighted_loss += loss.item() * count
            token_count += count
    finally:
        model.train(was_training)

    mean_loss = weighted_loss / token_count
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = math.inf
    return EvaluationResult(mean_loss, perplexity, token_count)
