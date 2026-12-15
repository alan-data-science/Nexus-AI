"""Training loop for next-token prediction.

Features: AdamW with decoupled weight decay (no decay on norms/biases/embeddings),
linear warmup + cosine decay, gradient accumulation, gradient clipping,
bf16/fp16 automatic mixed precision on CUDA, throughput logging, and exact
resume (model, optimizer, step, history, and RNG state).
"""

from __future__ import annotations

import math
import platform
import time
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from llm.checkpoints import save_checkpoint
from llm.model import GPTLanguageModel
from llm.training.batches import TokenSource, get_batch, token_count
from llm.training.config import TrainingConfig


def learning_rate_at(step: int, config: TrainingConfig) -> float:
    """Return the learning rate for a 1-indexed optimizer step."""
    if config.warmup_steps and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if config.lr_schedule == "constant":
        return config.learning_rate
    decay_steps = max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, (step - config.warmup_steps) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    minimum = config.learning_rate * config.min_lr_ratio
    return minimum + (config.learning_rate - minimum) * cosine


def resolve_precision(config: TrainingConfig, device: torch.device) -> torch.dtype | None:
    """Pick an autocast dtype; mixed precision is only used on CUDA."""
    if device.type != "cuda" or config.mixed_precision == "off":
        return None
    if config.mixed_precision == "fp16":
        return torch.float16
    if config.mixed_precision == "bf16" or torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def build_optimizer(model: GPTLanguageModel, config: TrainingConfig) -> torch.optim.AdamW:
    """AdamW that decays only matrix weights, the standard GPT recipe."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        is_embedding = "embedding" in name
        (decay if parameter.ndim >= 2 and not is_embedding else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=(0.9, 0.95))


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    torch.set_rng_state(state["cpu"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([tensor.cpu() for tensor in state["cuda"]])


@torch.no_grad()
def _estimate_loss(
    model: GPTLanguageModel,
    token_splits: dict[str, TokenSource],
    config: TrainingConfig,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    try:
        for split_name, tokens in token_splits.items():
            losses = []
            for _ in range(config.eval_batches):
                inputs, targets = get_batch(
                    tokens, config.batch_size, model.config.max_seq_len, device
                )
                with _autocast(device, autocast_dtype):
                    logits = model(inputs)
                losses.append(
                    F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1)
                    ).item()
                )
            results[split_name] = sum(losses) / len(losses)
    finally:
        model.train(was_training)
    return results


def _autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_manifest(
    model: GPTLanguageModel,
    config: TrainingConfig,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    dataset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe how a checkpoint was produced, for reproducibility audits."""
    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or "cpu",
        "precision": str(autocast_dtype).replace("torch.", "") if autocast_dtype else "fp32",
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "num_parameters": model.num_parameters(),
        "training_config": config.to_dict(),
    }
    if dataset_info:
        manifest["dataset"] = dataset_info
    return manifest


def train_model(
    model: GPTLanguageModel,
    train_tokens: TokenSource,
    validation_tokens: TokenSource,
    config: TrainingConfig,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    progress_callback: Callable[[dict[str, int | float]], None] | None = None,
    resume_state: dict[str, Any] | None = None,
    dataset_info: dict[str, Any] | None = None,
    tokenizer_name: str = "utf8-byte-v1",
    checkpoint_extra: dict[str, Any] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict[str, int | float]]:
    """Train with AdamW and return sampled training/validation loss history.

    Pass a loaded checkpoint payload as ``resume_state`` (with ``model``
    already restored from it) to continue a previous run exactly where it
    stopped.
    """
    if train_tokens.ndim != 1 or validation_tokens.ndim != 1:
        raise ValueError("Training and validation tokens must be one-dimensional.")
    block_size = model.config.max_seq_len
    if token_count(train_tokens) <= block_size or token_count(validation_tokens) <= block_size:
        raise ValueError(
            "Both train and validation splits must be longer than model max_seq_len."
        )

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(target_device)
    optimizer = build_optimizer(model, config)
    autocast_dtype = resolve_precision(config, target_device)
    scaler = torch.amp.GradScaler(
        target_device.type, enabled=autocast_dtype == torch.float16
    )
    history: list[dict[str, int | float]] = []
    start_step = 1
    if resume_state is not None:
        if "optimizer_state_dict" in resume_state:
            try:
                optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            except ValueError:
                # Checkpoints from before parameter-grouped AdamW use one group.
                warnings.warn(
                    "Optimizer state is incompatible with this optimizer layout; "
                    "resuming with fresh AdamW moments.",
                    stacklevel=2,
                )
        history = list(resume_state.get("history", []))
        start_step = int(resume_state.get("step", 0)) + 1
        _restore_rng_state(resume_state.get("rng_state"))
        if start_step > config.max_steps:
            return history
    else:
        torch.manual_seed(config.seed)

    manifest = build_manifest(model, config, target_device, autocast_dtype, dataset_info)
    splits = {"train": train_tokens, "validation": validation_tokens}
    tokens_per_step = config.batch_size * block_size * config.gradient_accumulation_steps
    window_start = time.perf_counter()
    window_steps = 0

    for step in range(start_step, config.max_steps + 1):
        model.train()
        learning_rate = learning_rate_at(step, config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        step_loss = 0.0
        for _ in range(config.gradient_accumulation_steps):
            inputs, targets = get_batch(train_tokens, config.batch_size, block_size, target_device)
            with _autocast(target_device, autocast_dtype):
                logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1)
            ) / config.gradient_accumulation_steps
            scaler.scale(loss).backward()
            step_loss += loss.item()

        grad_norm = 0.0
        if config.grad_clip is not None:
            scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        window_steps += 1

        if step % config.eval_interval == 0 or step == config.max_steps:
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            elapsed = max(time.perf_counter() - window_start, 1e-9)
            losses = _estimate_loss(model, splits, config, target_device, autocast_dtype)
            record: dict[str, int | float] = {
                "step": step,
                "train_loss": losses["train"],
                "validation_loss": losses["validation"],
                "batch_loss": step_loss,
                "learning_rate": learning_rate,
                "grad_norm": grad_norm,
                "tokens_per_second": tokens_per_step * window_steps / elapsed,
            }
            history.append(record)
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer=optimizer,
                    step=step,
                    history=history,
                    tokenizer_name=tokenizer_name,
                    extra={
                        **(checkpoint_extra or {}),
                        "manifest": manifest,
                        "rng_state": _rng_state(),
                    },
                )
            if progress_callback is not None:
                progress_callback(record.copy())
            window_start = time.perf_counter()
            window_steps = 0
            if should_stop is not None and should_stop():
                break

    return history
