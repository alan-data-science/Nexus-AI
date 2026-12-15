"""Configuration for instruction-tuning a small causal language model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FineTuningConfig:
    """Model, LoRA, data, and resource settings for supervised fine-tuning."""

    model_name_or_path: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    dataset_path: str = "fine_tuning/datasets/sample_instructions.jsonl"
    output_dir: str = "fine_tuning/adapters/smollm2-nexus-lora"
    max_seq_len: int = 256
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    epochs: int = 10
    max_steps: int = 20
    learning_rate: float = 0.0002
    validation_fraction: float = 0.15
    seed: int = 1337
    logging_steps: int = 1
    eval_steps: int = 5
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    use_4bit: bool = False
    min_free_vram_mb: int = 1200
    min_free_ram_mb: int = 1800

    def __post_init__(self) -> None:
        if not self.model_name_or_path.strip():
            raise ValueError("model_name_or_path cannot be empty.")
        if not self.dataset_path.strip():
            raise ValueError("dataset_path cannot be empty.")
        if not self.output_dir.strip():
            raise ValueError("output_dir cannot be empty.")
        for name in (
            "max_seq_len",
            "batch_size",
            "gradient_accumulation_steps",
            "epochs",
            "max_steps",
            "logging_steps",
            "eval_steps",
            "lora_rank",
            "lora_alpha",
            "min_free_vram_mb",
            "min_free_ram_mb",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in the range [0, 1).")
        if not self.target_modules:
            raise ValueError("target_modules must contain at least one module name.")

    @classmethod
    def from_json(cls, path: str | Path) -> FineTuningConfig:
        """Load configuration from a JSON object."""
        with Path(path).open(encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("The fine-tuning configuration must be a JSON object.")
        if "target_modules" in values:
            values["target_modules"] = tuple(values["target_modules"])
        return cls(**values)

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible fine-tuning settings."""
        values = asdict(self)
        values["target_modules"] = list(self.target_modules)
        return values
