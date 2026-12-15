"""Tests for planning, permissioned tools, history, and LangGraph execution."""

import pytest

from agents.history import TaskHistory
from agents.planner.planner import create_plan
from agents.schemas import ReviewResult
from agents.workflows.graph import _review_route, execute_task
from llm.model_interface import ModelInfo
from tools.file_tools.workspace import (
    ApprovalRequiredError,
    read_workspace_file,
    write_workspace_file,
)
from tools.search.workspace_search import search_workspace


def test_planner_returns_structured_specialized_steps() -> None:
    plan = create_plan("Research transformer files and save a report")

    assert plan.save_requested
    assert [step.agent for step in plan.steps] == [
        "researcher",
        "analyst",
        "document",
        "reviewer",
    ]


def test_planner_respects_explicit_no_write_instructions() -> None:
    plan = create_plan("Summarize docs/MODEL_INTEGRATION.md. Do not save a file.")

    assert not plan.save_requested


def test_workspace_tools_restrict_traversal_and_require_write_approval(tmp_path) -> None:
    (tmp_path / "source.txt").write_text("approved local evidence", encoding="utf-8")

    assert read_workspace_file(tmp_path, "source.txt") == "approved local evidence"
    with pytest.raises(PermissionError, match="inside"):
        read_workspace_file(tmp_path, "..\\outside.txt")
    with pytest.raises(PermissionError, match="inside"):
        search_workspace(tmp_path, "Read ../outside.txt")
    with pytest.raises(ApprovalRequiredError, match="Human approval"):
        write_workspace_file(
            tmp_path, "report.md", "draft", approval_granted=False
        )


def test_workspace_search_honors_explicit_file_references(tmp_path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "MODEL_INTEGRATION.md").write_text(
        "SmolLM2 answers questions locally.\n"
        "The model is separate from the educational GPT.\n",
        encoding="utf-8",
    )
    (tmp_path / "NEXUS_LLM_AUDIT.md").write_text(
        "This unrelated audit discusses model architecture and training.\n",
        encoding="utf-8",
    )

    findings = search_workspace(
        tmp_path,
        "Read docs/MODEL_INTEGRATION.md and summarize the pretrained model.",
    )

    assert findings
    assert {finding["source"] for finding in findings} == {
        "docs/MODEL_INTEGRATION.md"
    }


def test_langgraph_workflow_researches_reviews_and_persists_history(tmp_path) -> None:
    (tmp_path / "notes.md").write_text(
        "Causal attention masks future tokens in a decoder model.",
        encoding="utf-8",
    )
    history_path = tmp_path / "history.sqlite3"

    result = execute_task(
        "Research causal attention and summarize the evidence.",
        workspace=tmp_path,
        history_path=history_path,
    )

    assert result["review"].passed
    assert "notes.md:1" in result["final_response"]
    assert [event["agent"] for event in result["execution_log"]] == [
        "planner",
        "researcher",
        "analyst",
        "document",
        "reviewer",
        "document",
        "workflow",
    ]
    saved = TaskHistory(history_path).get(result["task_id"])
    assert saved is not None
    assert saved["status"] == "completed"
    assert len(saved["execution_log"]) == 7


def test_selected_model_generates_labeled_supplemental_analysis(tmp_path) -> None:
    class TestModel:
        info = ModelInfo(
            provider="custom_gpt",
            model_type="custom",
            model_id="test-checkpoint",
        )

        def generate(self, prompt: str) -> str:
            assert "Causal attention masks future tokens." in prompt
            return "This draft insight is not independently verified."

    (tmp_path / "notes.md").write_text(
        "Causal attention masks future tokens.", encoding="utf-8"
    )
    result = execute_task(
        "Analyze causal attention.",
        workspace=tmp_path,
        history_path=tmp_path / "history.sqlite3",
        model=TestModel(),
    )

    assert "Model-generated supplemental insights (test-checkpoint)" in result[
        "final_response"
    ]
    assert "not independently verified" in result["final_response"]
    assert "test-checkpoint" in result["execution_log"][2]["message"]


def test_requested_document_is_not_written_without_approval(tmp_path) -> None:
    (tmp_path / "facts.txt").write_text("A model predicts tokens.", encoding="utf-8")

    result = execute_task(
        "Research tokens and save a report.",
        workspace=tmp_path,
        history_path=tmp_path / "history.sqlite3",
    )

    assert result["saved_path"] is None
    assert "Approval required" in result["final_response"]
    assert not (tmp_path / "docs" / "generated").exists()


def test_approved_document_is_saved_only_under_workspace(tmp_path) -> None:
    (tmp_path / "facts.txt").write_text("A model predicts tokens.", encoding="utf-8")

    result = execute_task(
        "Research tokens and save a report.",
        workspace=tmp_path,
        approval_granted=True,
        history_path=tmp_path / "history.sqlite3",
    )

    assert result["saved_path"].startswith("docs/generated/")
    assert (tmp_path / result["saved_path"]).is_file()


def test_reviewer_retry_routing_is_bounded() -> None:
    failed_review = ReviewResult(passed=False, issues=["Missing section"])

    assert _review_route({"review": failed_review, "retries": 2}) == "finalize"
    assert _review_route({"review": failed_review, "retries": 1}) == "revise"


def test_workflow_records_expected_tool_errors_then_reraises(
    tmp_path, monkeypatch
) -> None:
    def fail_research(workspace: str, query: str) -> list:
        raise OSError("workspace is unreadable")

    monkeypatch.setattr("agents.workflows.graph.research", fail_research)
    history_path = tmp_path / "history.sqlite3"

    with pytest.raises(OSError, match="unreadable"):
        execute_task(
            "Research local evidence.",
            workspace=tmp_path,
            history_path=history_path,
        )

    history = TaskHistory(history_path).list_recent()
    assert history[0]["status"] == "failed"
    assert history[0]["result"] == "workspace is unreadable"
