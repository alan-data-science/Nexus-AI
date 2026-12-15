"""Document agent that drafts a source-attributed Markdown report."""

from __future__ import annotations

from agents.schemas import AnalysisResult, Finding

KEY_PASSAGES = 3
MAX_PASSAGE_LINES = 14


def _quote(text: str) -> str:
    lines = text.splitlines()
    if len(lines) > MAX_PASSAGE_LINES:
        lines = lines[:MAX_PASSAGE_LINES] + ["…"]
    return "\n".join(f"> {line}" if line.strip() else ">" for line in lines)


def draft_report(
    task: str, analysis: AnalysisResult, findings: list[Finding]
) -> str:
    """Render the analysis into a Markdown report: answer, evidence, sources."""
    sections = [f"# Task report\n\n**Request:** {task.strip()}"]
    if analysis.answer:
        sections.append("## Answer\n\n" + "\n".join(f"- {item}" for item in analysis.answer))
    sections.append(f"## Summary\n\n{analysis.summary}")
    if findings:
        sections.append(
            "## Key passages\n\n"
            + "\n\n".join(
                f"### {finding.title or finding.source}\n\n`{finding.reference}`\n\n"
                f"{_quote(finding.excerpt)}"
                for finding in findings[:KEY_PASSAGES]
            )
        )
        if len(findings) > KEY_PASSAGES:
            sections.append(
                "## Other relevant passages\n\n"
                + "\n".join(
                    f"- **{finding.title or finding.source}** — `{finding.reference}`"
                    for finding in findings[KEY_PASSAGES:]
                )
            )
    else:
        sections.append("## Observations\n\n- No sourced observations were found.")
    if analysis.model_generated_insights is not None:
        sections.append(
            "## Model-generated supplemental insights "
            f"({analysis.model_id or 'model identity unavailable'})\n\n"
            f"> Unverified model output; use the sourced passages and "
            f"limitations to assess it.\n\n{analysis.model_generated_insights}"
        )
    if findings:
        references = sorted({finding.reference for finding in findings})
        sections.append("## Sources\n\n" + "\n".join(f"- `{ref}`" for ref in references))
    sections.append(
        "## Limitations\n\n"
        + "\n".join(f"- {item}" for item in analysis.limitations)
    )
    return "\n\n".join(sections) + "\n"
