"""Research agent backed by approved local workspace passage search."""

from __future__ import annotations

from pathlib import Path

from agents.schemas import Finding
from tools.search.workspace_search import search_workspace


def research(workspace: str | Path, query: str, max_results: int = 8) -> list[Finding]:
    """Find the most relevant workspace passages and keep their line ranges."""
    matches = search_workspace(workspace, query, max_results=max_results)
    return [
        Finding(
            source=str(match["source"]),
            line=int(match["line"]),
            end_line=int(match["end_line"]),
            title=str(match["title"]),
            excerpt=str(match["excerpt"]),
            score=float(match["score"]),
            query_terms=str(match["query_terms"]).split(),
        )
        for match in matches
    ]
