"""LangGraph orchestration for the NEXUS local research-and-report workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from agents.analyst.analyst import analyze
from agents.document.document import draft_report
from agents.history import TaskHistory
from agents.planner.planner import create_plan
from agents.researcher.researcher import research
from agents.reviewer.reviewer import review_report
from agents.state import AgentState
from llm.model_interface import TextGenerationModel
from tools.file_tools.workspace import write_workspace_file

MAX_REVIEW_RETRIES = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _event(agent: str, message: str) -> dict[str, str]:
    return {"agent": agent, "message": message}


def _review_route(state: AgentState) -> str:
    if state["review"].passed:
        return "persist"
    if state.get("retries", 0) <= MAX_REVIEW_RETRIES:
        return "revise"
    return "finalize"


def build_agent_graph(model: TextGenerationModel | None = None) -> Any:
    """Build and compile the multi-node graph with bounded review retries."""

    def planner_node(state: AgentState) -> dict[str, Any]:
        plan = create_plan(state["user_task"])
        return {
            "plan": plan,
            "retries": 0,
            "execution_log": state.get("execution_log", [])
            + [_event("planner", f"Created {len(plan.steps)} structured steps.")],
        }

    def researcher_node(state: AgentState) -> dict[str, Any]:
        findings = research(state["workspace"], state["user_task"])
        return {
            "findings": findings,
            "execution_log": state.get("execution_log", [])
            + [_event("researcher", f"Found {len(findings)} local source excerpts.")],
        }

    def analyst_node(state: AgentState) -> dict[str, Any]:
        analysis = analyze(state["user_task"], state.get("findings", []), model)
        message = "Produced evidence-limited analysis and caveats."
        if model is not None:
            message += f" Added unverified model output from {model.info.model_id}."
        return {
            "analysis": analysis,
            "execution_log": state.get("execution_log", [])
            + [_event("analyst", message)],
        }

    def document_node(state: AgentState) -> dict[str, Any]:
        document = draft_report(
            state["user_task"], state["analysis"], state.get("findings", [])
        )
        return {
            "document": document,
            "execution_log": state.get("execution_log", [])
            + [_event("document", "Drafted a Markdown report with source references.")],
        }

    def reviewer_node(state: AgentState) -> dict[str, Any]:
        review = review_report(state.get("document", ""))
        retries = state.get("retries", 0) + (0 if review.passed else 1)
        return {
            "review": review,
            "retries": retries,
            "execution_log": state.get("execution_log", [])
            + [
                _event(
                    "reviewer",
                    "Review passed."
                    if review.passed
                    else "Review requested a correction: " + "; ".join(review.issues),
                )
            ],
        }

    def persist_node(state: AgentState) -> dict[str, Any]:
        plan = state["plan"]
        if not plan.save_requested:
            return {
                "saved_path": None,
                "execution_log": state.get("execution_log", [])
                + [_event("document", "No file write was requested.")],
            }
        if not state.get("approval_granted", False):
            return {
                "saved_path": None,
                "execution_log": state.get("execution_log", [])
                + [_event("document", "Write held pending human approval.")],
            }
        relative_path = Path("docs") / "generated" / f"{state['task_id']}.md"
        saved_path = write_workspace_file(
            state["workspace"],
            relative_path,
            state["document"],
            approval_granted=True,
        )
        relative_saved_path = saved_path.relative_to(
            Path(state["workspace"]).resolve()
        ).as_posix()
        return {
            "saved_path": relative_saved_path,
            "execution_log": state.get("execution_log", [])
            + [_event("document", f"Saved the approved report to {relative_saved_path}.")],
        }

    def finalize_node(state: AgentState) -> dict[str, Any]:
        response = state["document"]
        if state["plan"].save_requested and not state.get("approval_granted", False):
            response += (
                "\n> Approval required: no file was written. Re-submit with explicit "
                "approval to save this report.\n"
            )
        elif state.get("saved_path"):
            response += f"\nSaved to `{state['saved_path']}`.\n"
        if not state["review"].passed:
            response += (
                "\n> Quality review did not pass within the retry limit: "
                + "; ".join(state["review"].issues)
                + "\n"
            )
        return {
            "final_response": response,
            "execution_log": state.get("execution_log", [])
            + [_event("workflow", "Task execution finished.")],
        }

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("document", document_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("persist", persist_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "document")
    graph.add_edge("document", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        _review_route,
        {"revise": "analyst", "persist": "persist", "finalize": "finalize"},
    )
    graph.add_edge("persist", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def execute_task(
    user_task: str,
    workspace: str | Path = PROJECT_ROOT,
    *,
    approval_granted: bool = False,
    history_path: str | Path | None = None,
    model: TextGenerationModel | None = None,
) -> AgentState:
    """Execute a task, persist its result and event log, and return final state."""
    if not user_task.strip():
        raise ValueError("Task must not be empty.")
    workspace_path = Path(workspace).expanduser().resolve(strict=True)
    task_id = str(uuid4())
    state: AgentState = {
        "task_id": task_id,
        "user_task": user_task,
        "workspace": str(workspace_path),
        "approval_granted": approval_granted,
        "execution_log": [],
    }
    history_file = Path(history_path) if history_path else PROJECT_ROOT / "memory" / "task_history.sqlite3"
    try:
        result = build_agent_graph(model).invoke(state)
    except (OSError, ValueError, RuntimeError) as exc:
        TaskHistory(history_file).record(
            task_id,
            user_task,
            "failed",
            str(exc),
            state.get("execution_log", []),
        )
        raise
    status = "completed" if result["review"].passed else "needs_review"
    TaskHistory(history_file).record(
        task_id,
        user_task,
        status,
        result["final_response"],
        result["execution_log"],
    )
    return result
