"""Explicit, resource-checked loading for Hugging Face base models and adapters."""

from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Any

import psutil
import torch

from fine_tuning.config import FineTuningConfig


def is_model_cached(model_name_or_path: str) -> bool:
    """Return whether model configuration and weight files are available locally."""
    model_path = os.path.expanduser(model_name_or_path)
    if os.path.isdir(model_path):
        config_available = os.path.isfile(os.path.join(model_path, "config.json"))
        weights_available = any(
            os.path.isfile(os.path.join(model_path, name))
            for name in (
                "model.safetensors",
                "pytorch_model.bin",
                "model.safetensors.index.json",
                "pytorch_model.bin.index.json",
            )
        )
        return config_available and weights_available

    from huggingface_hub import try_to_load_from_cache

    def cached_file(name: str) -> bool:
        cached_path = try_to_load_from_cache(model_name_or_path, name)
        return isinstance(cached_path, str) and os.path.isfile(cached_path)

    return cached_file("config.json") and any(
        cached_file(name)
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    )


def _estimate_parameters(model_config: Any) -> int:
    vocab_size = getattr(model_config, "vocab_size", 0)
    hidden_size = getattr(model_config, "hidden_size", 0)
    layers = getattr(model_config, "num_hidden_layers", 0)
    intermediate_size = getattr(model_config, "intermediate_size", None)
    if not isinstance(intermediate_size, int) or intermediate_size <= 0:
        intermediate_size = getattr(model_config, "n_inner", None)
    if not isinstance(intermediate_size, int) or intermediate_size <= 0:
        intermediate_size = hidden_size * 4
    dimensions = (vocab_size, hidden_size, layers, intermediate_size)
    if not all(isinstance(value, int) and value > 0 for value in dimensions):
        raise ValueError(
            "Could not estimate model size from its config; refusing an unbounded load."
        )
    embedding_parameters = vocab_size * hidden_size
    layer_parameters = layers * (
        4 * hidden_size * hidden_size
        + 3 * hidden_size * intermediate_size
        + 4 * hidden_size
    )
    return embedding_parameters + layer_parameters


def check_resources(
    config: FineTuningConfig, model_config: Any, device: torch.device
) -> dict[str, int]:
    """Reject model loads that exceed conservative free-memory estimates."""
    parameter_count = _estimate_parameters(model_config)
    activation_bytes = (
        config.max_seq_len
        * model_config.hidden_size
        * model_config.num_hidden_layers
        * config.batch_size
        * 12
    )
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        weight_multiplier = 0.5 if config.use_4bit else 2.5
        estimated_bytes = int(parameter_count * weight_multiplier) + activation_bytes
        estimated_mb = (estimated_bytes + (1024 * 1024 - 1)) // (1024 * 1024)
        required_mb = max(config.min_free_vram_mb, estimated_mb)
        available_mb = free_bytes // (1024 * 1024)
        if available_mb < required_mb:
            raise RuntimeError(
                f"Insufficient free GPU memory: {available_mb} MiB available, "
                f"approximately {required_mb} MiB required. Reduce sequence/batch "
                "size or use a smaller model."
            )
        return {
            "available_memory_mb": int(available_mb),
            "total_memory_mb": int(total_bytes // (1024 * 1024)),
            "estimated_parameters": parameter_count,
            "estimated_required_mb": int(required_mb),
        }

    available_mb = psutil.virtual_memory().available // (1024 * 1024)
    estimated_bytes = parameter_count * 8 + activation_bytes * 2
    estimated_mb = (estimated_bytes + (1024 * 1024 - 1)) // (1024 * 1024)
    required_mb = max(config.min_free_ram_mb, estimated_mb)
    if available_mb < required_mb:
        raise RuntimeError(
            f"Insufficient free system memory: {available_mb} MiB available, "
            f"approximately {required_mb} MiB required. Reduce sequence/batch "
            "size or use a smaller model."
        )
    return {
        "available_memory_mb": int(available_mb),
        "total_memory_mb": int(psutil.virtual_memory().total // (1024 * 1024)),
        "estimated_parameters": parameter_count,
        "estimated_required_mb": int(required_mb),
    }


def _quantization_config() -> Any:
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA; use LoRA with use_4bit=false instead.")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError(
            "QLoRA requires bitsandbytes. Install it with "
            "'python -m pip install -r requirements-qlora.txt'."
        )
    try:
        importlib.import_module("bitsandbytes")
        from transformers import BitsAndBytesConfig
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "bitsandbytes could not load for this platform/CUDA build. "
            "Use LoRA with use_4bit=false instead."
        ) from exc
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_model_and_tokenizer(
    config: FineTuningConfig,
    allow_download: bool = False,
    adapter_path: str | None = None,
) -> tuple[Any, Any, torch.device, dict[str, int]]:
    """Load a base model and tokenizer, requiring consent for uncached assets."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    local_files_only = not allow_download
    try:
        model_config = AutoConfig.from_pretrained(
            config.model_name_or_path,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
    except OSError as exc:
        if not allow_download:
            raise FileNotFoundError(
                f"Base model '{config.model_name_or_path}' is not fully cached. "
                "Retry with --allow-model-download to permit the Hugging Face download."
            ) from exc
        raise
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resources = check_resources(config, model_config, device)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The selected tokenizer has neither a pad nor EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    load_options: dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    transformers_version = importlib.import_module("transformers").__version__
    transformers_major = int(transformers_version.split(".", 1)[0])
    dtype_argument = "dtype" if transformers_major >= 5 else "torch_dtype"
    if transformers_major >= 5:
        load_options["use_kernels"] = False
    if config.use_4bit:
        load_options["quantization_config"] = _quantization_config()
        load_options["device_map"] = {"": 0}
    else:
        load_options[dtype_argument] = (
            torch.float16 if device.type == "cuda" else torch.float32
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path, **load_options
    )
    if not config.use_4bit:
        model.to(device)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    return model, tokenizer, device, resources
