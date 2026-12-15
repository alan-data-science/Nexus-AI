"""Structured data contracts shared by workflow agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    """One bounded action assigned to a specialized agent."""

    agent: str
    objective: str


class ExecutionPlan(BaseModel):
    """Validated task plan returned by the planner."""

    summary: str
    steps: list[PlanStep] = Field(min_length=1)
    save_requested: bool = False


class Finding(BaseModel):
    """Workspace evidence with a local source reference."""

    source: str
    line: int
    excerpt: str
    end_line: int | None = None
    title: str = ""
    score: float = 0.0
    query_terms: list[str] = Field(default_factory=list)

    @property
    def reference(self) -> str:
        if self.end_line and self.end_line != self.line:
            return f"{self.source}:{self.line}-{self.end_line}"
        return f"{self.source}:{self.line}"


class AnalysisResult(BaseModel):
    """Evidence-based analysis with explicit gaps."""

    summary: str
    observations: list[str]
    limitations: list[str]
    answer: list[str] = Field(default_factory=list)
    model_generated_insights: str | None = None
    model_id: str | None = None


class ReviewResult(BaseModel):
    """Quality review outcome and actionable issues."""

    passed: bool
    issues: list[str]
