"""Print local Python, PyTorch, GPU, and memory information."""

from __future__ import annotations

import json

from llm.hardware import detect_hardware


def main() -> None:
    print(json.dumps(detect_hardware(), indent=2))


if __name__ == "__main__":
    main()
