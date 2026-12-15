"""Typed state passed between LangGraph workflow nodes."""

from __future__ import annotations

from typing import Any, TypedDict

from agents.schemas import AnalysisResult, ExecutionPlan, Finding, ReviewResult


class AgentState(TypedDict, total=False):
    task_id: str
    user_task: str
    workspace: str
    approval_granted: bool
    plan: ExecutionPlan
    findings: list[Finding]
    analysis: AnalysisResult
    document: str
    review: ReviewResult
    retries: int
    saved_path: str | None
    final_response: str
    errors: list[str]
    execution_log: list[dict[str, Any]]
