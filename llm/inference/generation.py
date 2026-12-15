"""Autoregressive text generation for the educational GPT model.

Supports temperature, top-k, nucleus (top-p), and repetition-penalty sampling,
plus KV-cached incremental decoding and token-by-token streaming.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from llm.model import GPTLanguageModel


def _validate(
    model: GPTLanguageModel,
    token_ids: Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    repetition_penalty: float,
) -> None:
    if token_ids.ndim != 2 or token_ids.size(0) == 0 or token_ids.size(1) == 0:
        raise ValueError("token_ids must have shape (batch, non-empty sequence).")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if top_k is not None and not 1 <= top_k <= model.config.vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size.")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the range (0, 1].")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be at least 1.0.")


def sample_next_token(
    logits: Tensor,
    generated: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one token per batch row from (batch, vocab) next-token logits."""
    logits = logits.float()
    if repetition_penalty != 1.0:
        # CTRL-style penalty (Keskar et al., 2019) on already-generated tokens.
        previous = torch.gather(logits, 1, generated)
        previous = torch.where(
            previous > 0, previous / repetition_penalty, previous * repetition_penalty
        )
        logits = logits.scatter(1, generated, previous)
    logits = logits / temperature
    if top_k is not None:
        threshold = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Drop tokens once the mass *before* them already exceeds top_p, so the
        # most likely token is always kept.
        remove = (cumulative - torch.softmax(sorted_logits, dim=-1)) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            1, sorted_indices, sorted_logits
        )
    probabilities = torch.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


@torch.no_grad()
def stream_generate(
    model: GPTLanguageModel,
    token_ids: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
    stop_token_id: int | None = None,
) -> Iterator[Tensor]:
    """Yield each newly sampled (batch, 1) token tensor as it is produced.

    With ``use_cache`` the prompt is processed once and every later step feeds
    only the newest token through the network. When the sequence outgrows the
    context window, the cache is rebuilt from the most recent ``max_seq_len``
    tokens, which is exactly what uncached sliding-window decoding computes.
    """
    _validate(model, token_ids, max_new_tokens, temperature, top_k, top_p, repetition_penalty)
    was_training = model.training
    model.eval()
    max_len = model.config.max_seq_len
    generated = token_ids
    cache = model.new_cache() if use_cache else None
    try:
        if max_new_tokens == 0:
            return
        logits = model(generated[:, -max_len:], cache)[:, -1, :]
        for step in range(max_new_tokens):
            next_token = sample_next_token(
                logits, generated, temperature, top_k, top_p, repetition_penalty, generator
            )
            generated = torch.cat((generated, next_token), dim=1)
            if stop_token_id is not None and bool((next_token == stop_token_id).all()):
                break
            yield next_token
            if step == max_new_tokens - 1:
                break
            if cache is not None and cache.length < max_len:
                logits = model(next_token, cache)[:, -1, :]
            else:
                if cache is not None:
                    cache.reset()
                logits = model(generated[:, -max_len:], cache)[:, -1, :]
    finally:
        model.train(was_training)


def generate(
    model: GPTLanguageModel,
    token_ids: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    use_cache: bool = True,
    stop_token_id: int | None = None,
) -> Tensor:
    """Generate token IDs by repeatedly sampling the next-token distribution."""
    new_tokens = list(
        stream_generate(
            model,
            token_ids,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generator=generator,
            use_cache=use_cache,
            stop_token_id=stop_token_id,
        )
    )
    if not new_tokens:
        return token_ids
    return torch.cat([token_ids, *new_tokens], dim=1)
