"""Evaluate a locally saved PEFT adapter."""

from __future__ import annotations

import argparse
import json

from fine_tuning.config import FineTuningConfig
from fine_tuning.evaluation.metrics import evaluate_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fine_tuning.json")
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Permit download of missing base model/config files.",
    )
    args = parser.parse_args()
    config = FineTuningConfig.from_json(args.config)
    adapter_path = args.adapter or config.output_dir
    result = evaluate_adapter(
        config, adapter_path, allow_download=args.allow_model_download
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
