"""Run the local LangGraph task workflow."""

from __future__ import annotations

import argparse
import json

from agents.workflows.graph import execute_task
from llm.model_interface import load_text_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Task to research and summarize.")
    parser.add_argument("--workspace", default=".")
    parser.add_argument(
        "--approve-write",
        action="store_true",
        help="Explicitly approve saving a requested report under docs/generated/.",
    )
    parser.add_argument("--history-db", default=None)
    parser.add_argument(
        "--model-config",
        default=None,
        help="Optional JSON config selecting a local or explicitly adapted model.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading uncached Hugging Face model files.",
    )
    args = parser.parse_args()

    model = (
        load_text_model(
            args.model_config, allow_download=args.allow_model_download
        )
        if args.model_config
        else None
    )
    result = execute_task(
        args.task,
        workspace=args.workspace,
        approval_granted=args.approve_write,
        history_path=args.history_db,
        model=model,
    )
    print(result["final_response"])
    print(
        json.dumps(
            {
                "task_id": result["task_id"],
                "review": result["review"].model_dump(),
                "saved_path": result.get("saved_path"),
                "execution_log": result["execution_log"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
