"""Quality reviewer for report completeness and evidence attribution."""

from __future__ import annotations

from agents.schemas import ReviewResult


def review_report(document: str) -> ReviewResult:
    """Check structural requirements before finalizing a workflow result."""
    issues: list[str] = []
    if not document.startswith("# Task report"):
        issues.append("The report is missing its title.")
    if "## Summary" not in document:
        issues.append("The report is missing a summary.")
    if "## Limitations" not in document:
        issues.append("The report must state its limitations.")
    if not document.strip():
        issues.append("The report is empty.")
    return ReviewResult(passed=not issues, issues=issues)
