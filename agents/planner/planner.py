"""Planner that converts a request into distinct, validated agent steps."""

from __future__ import annotations

import re

from agents.schemas import ExecutionPlan, PlanStep


def create_plan(user_task: str) -> ExecutionPlan:
    """Create a bounded research, analysis, document, and review plan."""
    task = user_task.strip()
    if not task:
        raise ValueError("Task must not be empty.")
    lowered = task.lower()
    write_denied = re.search(
        r"\b(?:do not|don't|dont|never)\s+(?:save|write|export|create)\b"
        r"|\bwithout\s+(?:saving|writing|exporting)\b"
        r"|\bno\s+(?:need to\s+)?(?:file\s+)?(?:save|write|export)\b",
        lowered,
    )
    save_requested = not write_denied and any(
        phrase in lowered for phrase in ("save ", "write ", "create a file", "export ")
    )
    return ExecutionPlan(
        summary=task,
        save_requested=save_requested,
        steps=[
            PlanStep(
                agent="researcher",
                objective="Find relevant evidence in approved workspace files.",
            ),
            PlanStep(
                agent="analyst",
                objective="Separate sourced observations from missing information.",
            ),
            PlanStep(
                agent="document",
                objective="Draft a concise report with source references.",
            ),
            PlanStep(
                agent="reviewer",
                objective="Check completeness, evidence links, and approval requirements.",
            ),
        ],
    )
