"""Fine-tune a small Hugging Face causal model with a PEFT LoRA adapter."""

from __future__ import annotations

import argparse
import json

from fine_tuning.config import FineTuningConfig
from fine_tuning.training.pipeline import run_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fine_tuning.json")
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Permit Hugging Face to download model/config files not already cached.",
    )
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Use QLoRA; requires a compatible CUDA and bitsandbytes installation.",
    )
    args = parser.parse_args()
    config = FineTuningConfig.from_json(args.config)
    if args.use_4bit:
        from dataclasses import replace

        config = replace(config, use_4bit=True)

    def report_progress(event: dict[str, int | float]) -> None:
        print(json.dumps(event), flush=True)

    result = run_finetuning(
        config,
        allow_download=args.allow_model_download,
        progress_callback=report_progress,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
