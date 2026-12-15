"""Configuration for the educational GPT model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

NORM_TYPES = ("layernorm", "rmsnorm")
MLP_TYPES = ("gelu", "swiglu")
POSITION_TYPES = ("learned", "rope")


@dataclass(frozen=True)
class GPTConfig:
    """Architecture and dropout settings for a compact GPT model.

    The defaults reproduce the original GPT-2-style architecture so that
    existing checkpoints keep loading. Setting ``norm="rmsnorm"``,
    ``mlp="swiglu"``, ``position="rope"``, ``tie_embeddings=True`` and
    ``bias=False`` gives a LLaMA-style decoder (see ``configs/modern_gpt.json``).
    """

    vocab_size: int = 256
    max_seq_len: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 128
    d_ff: int = 512
    dropout: float = 0.1
    norm: str = "layernorm"
    mlp: str = "gelu"
    position: str = "learned"
    tie_embeddings: bool = False
    bias: bool = True
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        """Reject architecture values that cannot form a valid Transformer."""
        for name in ("vocab_size", "max_seq_len", "n_layers", "n_heads", "d_model", "d_ff"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if self.norm not in NORM_TYPES:
            raise ValueError(f"norm must be one of {NORM_TYPES}.")
        if self.mlp not in MLP_TYPES:
            raise ValueError(f"mlp must be one of {MLP_TYPES}.")
        if self.position not in POSITION_TYPES:
            raise ValueError(f"position must be one of {POSITION_TYPES}.")
        if self.position == "rope" and self.head_dim % 2:
            raise ValueError("Rotary embeddings require an even head dimension.")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be greater than zero.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_json(cls, path: str | Path) -> GPTConfig:
        """Load a model configuration from a JSON file."""
        with Path(path).open(encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("The model configuration must be a JSON object.")
        return cls(**values)

    def to_dict(self) -> dict[str, int | float | str | bool]:
        """Return JSON-compatible model settings."""
        return asdict(self)
