"""Evaluation of saved PEFT adapters on the local instruction split."""

from __future__ import annotations

from torch.utils.data import DataLoader

from fine_tuning.config import FineTuningConfig
from fine_tuning.model_loading import load_model_and_tokenizer
from fine_tuning.training.pipeline import (
    collate_instruction_batch,
    evaluate_model,
    load_instruction_splits,
)


def evaluate_adapter(
    config: FineTuningConfig,
    adapter_path: str,
    allow_download: bool = False,
) -> dict[str, float | int | str]:
    """Evaluate an adapter on held-out examples without training or saving."""
    model, tokenizer, device, resources = load_model_and_tokenizer(
        config, allow_download=allow_download, adapter_path=adapter_path
    )
    _, validation_data = load_instruction_splits(
        config.dataset_path, tokenizer, config
    )
    batches = DataLoader(
        validation_data,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=lambda rows: collate_instruction_batch(
            rows, tokenizer.pad_token_id
        ),
    )
    loss = evaluate_model(model, batches, device)
    return {
        "adapter": adapter_path,
        "validation_loss": loss,
        "validation_examples": len(validation_data),
        "device": str(device),
        "available_memory_mb": resources["available_memory_mb"],
    }
