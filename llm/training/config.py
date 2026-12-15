"""Training configuration for the small GPT model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

LR_SCHEDULES = ("constant", "cosine")
PRECISIONS = ("auto", "off", "bf16", "fp16")


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for next-token language-model training."""

    batch_size: int = 8
    max_steps: int = 200
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    validation_fraction: float = 0.1
    eval_interval: int = 20
    eval_batches: int = 8
    seed: int = 1337
    lr_schedule: str = "cosine"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    grad_clip: float | None = 1.0
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "auto"

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "max_steps",
            "eval_interval",
            "eval_batches",
            "gradient_accumulation_steps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}.")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in the range [0, max_steps).")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be between 0 and 1.")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive or null.")
        if self.mixed_precision not in PRECISIONS:
            raise ValueError(f"mixed_precision must be one of {PRECISIONS}.")

    @classmethod
    def from_json(cls, path: str | Path) -> TrainingConfig:
        """Load training settings from a JSON object."""
        with Path(path).open(encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("The training configuration must be a JSON object.")
        return cls(**values)

    def to_dict(self) -> dict[str, int | float | str | None]:
        """Return JSON-compatible training settings."""
        return asdict(self)
