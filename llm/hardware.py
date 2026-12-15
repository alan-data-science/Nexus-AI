"""Hardware and runtime discovery for local NEXUS-LLM experiments."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from typing import Any

import psutil
import torch


def _query_nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    """Return NVIDIA GPU details when the NVIDIA utility is available."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return [], "nvidia-smi was not found; NVIDIA GPU details are unavailable."

    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [], f"nvidia-smi could not query the GPU: {exc}"

    devices: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        match = re.match(r"^\s*(.+?),\s*(\d+)\s*$", line)
        if match:
            devices.append(
                {
                    "name": match.group(1).strip(),
                    "vram_total_mb": int(match.group(2)),
                }
            )
    if result.stdout.strip() and not devices:
        return [], "nvidia-smi returned GPU data in an unrecognized format."
    return devices, None


def detect_hardware() -> dict[str, Any]:
    """Describe Python, PyTorch/CUDA, NVIDIA GPUs, and available system RAM."""
    gpus, gpu_warning = _query_nvidia_smi()
    cuda_available = torch.cuda.is_available()
    cuda_devices: list[dict[str, Any]] = []

    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "vram_total_mb": properties.total_memory // (1024 * 1024),
                }
            )

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": cuda_devices,
        "nvidia_gpus": gpus,
        "system_memory_total_mb": psutil.virtual_memory().total // (1024 * 1024),
        "system_memory_available_mb": psutil.virtual_memory().available
        // (1024 * 1024),
        "warning": gpu_warning,
    }
