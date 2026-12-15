"""LoRA/QLoRA supervised fine-tuning with local datasets and progress metrics."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from fine_tuning.config import FineTuningConfig
from fine_tuning.data import encode_chat_example
from fine_tuning.model_loading import load_model_and_tokenizer


def load_instruction_splits(
    dataset_path: str | Path, tokenizer: Any, config: FineTuningConfig
) -> tuple[Any, Any]:
    """Load a local JSONL instruction file and tokenize train/validation splits."""
    from datasets import load_dataset

    data_path = Path(dataset_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {data_path}")
    raw = load_dataset("json", data_files=str(data_path), split="train")
    required = {"instruction", "response"}
    if not required.issubset(raw.column_names):
        raise ValueError(
            "Every JSONL record must include 'instruction' and 'response' fields."
        )
    if len(raw) < 2:
        raise ValueError("At least two examples are required for train/validation.")
    split = raw.train_test_split(
        test_size=config.validation_fraction, seed=config.seed, shuffle=True
    )
    remove_columns = raw.column_names

    def encode(row: dict[str, Any]) -> dict[str, list[int]]:
        return encode_chat_example(row, tokenizer, config.max_seq_len)

    train_data = split["train"].map(encode, remove_columns=remove_columns)
    validation_data = split["test"].map(encode, remove_columns=remove_columns)
    train_data = train_data.filter(
        lambda row: any(value != -100 for value in row["labels"])
    )
    validation_data = validation_data.filter(
        lambda row: any(value != -100 for value in row["labels"])
    )
    if len(train_data) == 0 or len(validation_data) == 0:
        raise ValueError(
            "Tokenization left an empty split. Increase max_seq_len or add shorter examples."
        )
    return train_data, validation_data


def collate_instruction_batch(
    examples: list[dict[str, list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Pad instruction examples while ignoring prompt and padding labels."""
    input_ids = [
        torch.tensor(example["input_ids"], dtype=torch.long) for example in examples
    ]
    labels = [
        torch.tensor(example["labels"], dtype=torch.long) for example in examples
    ]
    padded_inputs = pad_sequence(
        input_ids, batch_first=True, padding_value=pad_token_id
    )
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(row) for row in input_ids], dtype=torch.long)
    positions = torch.arange(padded_inputs.size(1)).unsqueeze(0)
    attention_mask = (positions < lengths.unsqueeze(1)).long()
    return {
        "input_ids": padded_inputs,
        "attention_mask": attention_mask,
        "labels": padded_labels,
    }


@torch.no_grad()
def evaluate_model(
    model: Any, batches: DataLoader, device: torch.device
) -> float:
    """Compute token-weighted validation loss without updating model weights."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    supervised_tokens = 0
    try:
        for batch in batches:
            moved = {name: value.to(device) for name, value in batch.items()}
            token_count = int((moved["labels"] != -100).sum().item())
            if token_count == 0:
                continue
            result = model(**moved)
            total_loss += float(result.loss.item()) * token_count
            supervised_tokens += token_count
    finally:
        model.train(was_training)
    if not supervised_tokens:
        raise ValueError("Validation data contains no response tokens.")
    return total_loss / supervised_tokens


def run_finetuning(
    config: FineTuningConfig,
    allow_download: bool = False,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Train and save a PEFT adapter; downloads occur only with explicit consent."""
    from peft import LoraConfig, TaskType, get_peft_model

    model, tokenizer, device, resources = load_model_and_tokenizer(
        config, allow_download=allow_download
    )
    train_data, validation_data = load_instruction_splits(
        config.dataset_path, tokenizer, config
    )

    def collate(rows):
        return collate_instruction_batch(rows, tokenizer.pad_token_id)

    train_batches = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_batches = DataLoader(
        validation_data,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    before_loss = evaluate_model(model, validation_batches, device)
    enable_checkpointing = getattr(model, "activation_checkpointing_enable", None)
    if not callable(enable_checkpointing):
        enable_checkpointing = getattr(model, "gradient_checkpointing_enable", None)
    if callable(enable_checkpointing):
        enable_checkpointing()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.target_modules),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters == 0:
        raise RuntimeError("PEFT created no trainable adapter parameters.")
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, int | float]] = []
    global_step = 0
    epoch_loss = 0.0
    epoch_micro_steps = 0
    model.train()

    for epoch in range(config.epochs):
        for batch_index, batch in enumerate(train_batches):
            batch = {name: value.to(device) for name, value in batch.items()}
            accumulation_start = (
                batch_index // config.gradient_accumulation_steps
            ) * config.gradient_accumulation_steps
            accumulation_size = min(
                config.gradient_accumulation_steps,
                len(train_batches) - accumulation_start,
            )
            amp = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with amp:
                output = model(**batch)
                loss = output.loss
            (loss / accumulation_size).backward()
            epoch_loss += float(loss.detach().item())
            epoch_micro_steps += 1
            is_update = (
                (batch_index + 1) % config.gradient_accumulation_steps == 0
                or batch_index + 1 == len(train_batches)
            )
            if not is_update:
                continue

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if progress_callback is not None and (
                global_step % config.logging_steps == 0
            ):
                progress_callback(
                    {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "train_loss": epoch_loss / epoch_micro_steps,
                        "trainable_parameters": trainable_parameters,
                    }
                )
            if global_step % config.eval_steps == 0:
                validation_loss = evaluate_model(model, validation_batches, device)
                history.append(
                    {
                        "step": global_step,
                        "train_loss": epoch_loss / epoch_micro_steps,
                        "validation_loss": validation_loss,
                    }
                )
                epoch_loss = 0.0
                epoch_micro_steps = 0
                model.train()
            if global_step >= config.max_steps:
                break
        if global_step >= config.max_steps:
            break

    if global_step == 0:
        raise RuntimeError("No optimizer steps were run; check the dataset and config.")
    after_loss = evaluate_model(model, validation_batches, device)
    if not history or int(history[-1]["step"]) != global_step:
        history.append(
            {
                "step": global_step,
                "train_loss": epoch_loss / max(epoch_micro_steps, 1),
                "validation_loss": after_loss,
            }
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    result: dict[str, Any] = {
        "base_model": config.model_name_or_path,
        "base_validation_loss": before_loss,
        "adapter_validation_loss": after_loss,
        "trainable_parameters": trainable_parameters,
        "steps": global_step,
        "device": str(device),
        "resources": resources,
        "history": history,
        "config": config.to_dict(),
    }
    (output_dir / "training_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
