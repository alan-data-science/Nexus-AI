"""Causal multi-head self-attention with optional RoPE and a KV cache."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llm.model.config import GPTConfig


@dataclass
class KVCache:
    """Per-layer cached keys/values for incremental autoregressive decoding.

    Each entry holds tensors shaped ``(batch, heads, cached_tokens, head_dim)``.
    Reusing past keys/values turns every decoding step from O(T) full-sequence
    recomputation into a single-token forward pass.
    """

    layers: list[tuple[Tensor, Tensor] | None] = field(default_factory=list)

    @classmethod
    def empty(cls, n_layers: int) -> KVCache:
        return cls([None] * n_layers)

    @property
    def length(self) -> int:
        first = self.layers[0] if self.layers else None
        return 0 if first is None else first[0].size(2)

    def reset(self) -> None:
        self.layers = [None] * len(self.layers)


def rotary_tables(config: GPTConfig) -> tuple[Tensor, Tensor]:
    """Precompute RoPE cosine/sine tables shaped (max_seq_len, head_dim / 2)."""
    exponents = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    inverse_frequency = 1.0 / (config.rope_theta**exponents)
    positions = torch.arange(config.max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inverse_frequency)
    return angles.cos(), angles.sin()


def apply_rotary(values: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate (batch, heads, seq, head_dim) pairs by position-dependent angles."""
    even, odd = values[..., 0::2], values[..., 1::2]
    cos = cos.to(values.dtype)
    sin = sin.to(values.dtype)
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that prevents access to future positions.

    Uses ``torch.nn.functional.scaled_dot_product_attention`` so PyTorch can
    dispatch to fused Flash / memory-efficient kernels when available.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.max_seq_len = config.max_seq_len
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.projection = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.use_rope = config.position == "rope"
        if self.use_rope:
            cos, sin = rotary_tables(config)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        inputs: Tensor,
        cache: KVCache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        """Apply causal attention to a (batch, sequence, channels) tensor."""
        batch_size, sequence_length, channels = inputs.shape
        past_length = 0
        if cache is not None and cache.layers[layer_index] is not None:
            past_length = cache.layers[layer_index][0].size(2)
        if past_length + sequence_length > self.max_seq_len:
            raise ValueError(
                "Input sequence exceeds the configured maximum sequence length."
            )

        query, key, value = (
            self.qkv(inputs)
            .view(batch_size, sequence_length, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if self.use_rope:
            positions = slice(past_length, past_length + sequence_length)
            cos, sin = self.rope_cos[positions], self.rope_sin[positions]
            query = apply_rotary(query, cos, sin)
            key = apply_rotary(key, cos, sin)

        if cache is not None:
            previous = cache.layers[layer_index]
            if previous is not None:
                key = torch.cat((previous[0], key), dim=2)
                value = torch.cat((previous[1], value), dim=2)
            cache.layers[layer_index] = (key, value)

        mask: Tensor | None = None
        is_causal = False
        if past_length == 0:
            is_causal = sequence_length > 1
        elif sequence_length > 1:
            # Queries sit at the end of the key sequence: offset the causal mask.
            total = past_length + sequence_length
            mask = torch.ones(
                sequence_length, total, dtype=torch.bool, device=inputs.device
            ).tril(diagonal=past_length)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, channels)
        return self.residual_dropout(self.projection(attended))
