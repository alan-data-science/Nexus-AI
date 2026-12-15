"""GPT-style decoder-only Transformer and language-model head."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llm.model.attention import CausalSelfAttention, KVCache
from llm.model.config import GPTConfig


class RMSNorm(nn.Module):
    """Root-mean-square normalization (Zhang & Sennrich, 2019), as in LLaMA."""

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, inputs: Tensor) -> Tensor:
        normalized = inputs.float() * torch.rsqrt(
            inputs.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.type_as(inputs) * self.weight


def make_norm(config: GPTConfig) -> nn.Module:
    if config.norm == "rmsnorm":
        return RMSNorm(config.d_model)
    return nn.LayerNorm(config.d_model, bias=config.bias)


class FeedForward(nn.Module):
    """Position-wise GELU MLP used inside each Transformer block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=config.bias),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    @property
    def output_projection(self) -> nn.Linear:
        return self.network[2]

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)


class SwiGLUFeedForward(nn.Module):
    """Gated SiLU MLP (Shazeer, 2020) used by LLaMA, Mistral, and Qwen."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    @property
    def output_projection(self) -> nn.Linear:
        return self.down

    def forward(self, inputs: Tensor) -> Tensor:
        return self.dropout(self.down(F.silu(self.gate(inputs)) * self.up(inputs)))


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer block with residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = make_norm(config)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = make_norm(config)
        self.feed_forward = (
            SwiGLUFeedForward(config) if config.mlp == "swiglu" else FeedForward(config)
        )

    def forward(
        self, inputs: Tensor, cache: KVCache | None = None, layer_index: int = 0
    ) -> Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs), cache, layer_index)
        return inputs + self.feed_forward(self.feed_forward_norm(inputs))


class GPTLanguageModel(nn.Module):
    """Small decoder-only Transformer that returns next-token logits."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        if config.position == "learned":
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layers))
        )
        self.final_norm = make_norm(config)
        self.language_model_head = nn.Linear(
            config.d_model, config.vocab_size, bias=config.bias and not config.tie_embeddings
        )
        self.apply(self._initialize_weights)
        # GPT-2 scaled init: keep residual-stream variance stable with depth.
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.projection.weight, mean=0.0, std=residual_std)
            nn.init.normal_(
                block.feed_forward.output_projection.weight, mean=0.0, std=residual_std
            )
        if config.tie_embeddings:
            self.language_model_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Count unique trainable parameters (tied weights are counted once)."""
        return sum(parameter.numel() for parameter in self.parameters())

    def new_cache(self) -> KVCache:
        return KVCache.empty(self.config.n_layers)

    def forward(self, token_ids: Tensor, cache: KVCache | None = None) -> Tensor:
        """Return vocabulary logits for each input token position.

        When ``cache`` is given, ``token_ids`` are treated as continuing the
        cached sequence and the cache is extended in place.
        """
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence).")
        _, sequence_length = token_ids.shape
        past_length = cache.length if cache is not None else 0
        if past_length + sequence_length > self.config.max_seq_len:
            raise ValueError(
                "Input sequence exceeds the configured maximum sequence length."
            )

        hidden = self.token_embedding(token_ids)
        if self.config.position == "learned":
            positions = torch.arange(
                past_length, past_length + sequence_length, device=token_ids.device
            )
            hidden = hidden + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        for layer_index, block in enumerate(self.blocks):
            hidden = block(hidden, cache, layer_index)
        return self.language_model_head(self.final_norm(hidden))
