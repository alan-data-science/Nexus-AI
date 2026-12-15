"""Search small, text-based files within an approved workspace.

Files are split into passages (doc sections, functions, classes), ranked with
Okapi BM25 plus a light source prior, and misspelled query terms are corrected
against the indexed vocabulary.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from tools.file_tools.workspace import read_workspace_file, resolve_workspace_path
from tools.search.bm25 import BM25Index, correct_terms, tokenize
from tools.search.passages import Passage, chunk_file

MAX_EXCERPT_CHARS = 1500

ALLOWED_SUFFIXES = {".md", ".txt", ".py", ".json", ".jsonl"}
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    ".venv-1",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "assets",
    "generated",
}
FILE_REFERENCE_PATTERN = re.compile(
    r"(?<![\w.-])(?:[\w.-]+[\\/])*[\w.-]+\."
    r"(?:md|txt|py|json|jsonl)(?![\w])",
    re.IGNORECASE,
)


def search_workspace(
    workspace: str | Path,
    query: str,
    *,
    max_results: int = 12,
    max_file_bytes: int = 1_000_000,
) -> list[dict[str, str | int | float]]:
    """Return the best matching passages with workspace-relative line ranges."""
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100.")
    root = Path(workspace).expanduser().resolve(strict=True)
    explicit_paths = list(dict.fromkeys(FILE_REFERENCE_PATTERN.findall(query)))
    if explicit_paths:
        paths = []
        for value in explicit_paths:
            relative_path = PurePosixPath(value.replace("\\", "/"))
            if {part.lower() for part in relative_path.parts} & EXCLUDED_PARTS:
                raise PermissionError(
                    "Search paths cannot reference excluded environment directories."
                )
            resolved_path = resolve_workspace_path(root, relative_path)
            if not resolved_path.is_file():
                raise FileNotFoundError(
                    f"Workspace file does not exist: {relative_path}"
                )
            if resolved_path.suffix.lower() not in ALLOWED_SUFFIXES:
                raise ValueError("The requested file type is not searchable.")
            paths.append(resolved_path)
    else:
        # Tests contain example questions and fixtures, which pollute answers;
        # search them only when the question is about tests.
        include_tests = bool({"test", "tests", "pytest"} & set(query.lower().split()))
        paths = (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in ALLOWED_SUFFIXES
            and not EXCLUDED_PARTS.intersection(
                part.lower() for part in path.relative_to(root).parts
            )
            and (include_tests or path.relative_to(root).parts[0] != "tests")
        )

    passages: list[Passage] = []
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        try:
            content = read_workspace_file(
                root, path.relative_to(root), max_file_bytes
            )
        except (UnicodeDecodeError, ValueError):
            continue
        passages.extend(chunk_file(path.relative_to(root).as_posix(), content))

    topical_terms = tokenize(FILE_REFERENCE_PATTERN.sub(" ", query))
    if explicit_paths and not topical_terms:
        # "Summarize docs/X.md": return the file's passages in reading order.
        return [_result(passage, 1.0, []) for passage in passages[:max_results]]

    documents = [_passage_tokens(passage) for passage in passages]
    index = BM25Index(documents)
    query_terms = tokenize(FILE_REFERENCE_PATTERN.sub(" ", query)) or tokenize(query)
    if not query_terms:
        query_terms = [query.strip().lower()]
    query_terms = correct_terms(query_terms, index.document_frequency)

    scored = [
        (position, score * _prior(passages[position]))
        for position, score in index.search(query_terms, len(passages))
    ]
    scored.sort(key=lambda pair: -pair[1])
    return [
        _result(passages[position], score, query_terms)
        for position, score in scored[:max_results]
    ]


def _result(passage: Passage, score: float, query_terms: list[str]) -> dict[str, str | int | float]:
    return {
        "source": passage.source,
        "line": passage.start_line,
        "end_line": passage.end_line,
        "title": passage.title,
        "kind": passage.kind,
        "excerpt": passage.text[:MAX_EXCERPT_CHARS],
        "score": round(score, 4),
        "query_terms": " ".join(query_terms),
    }


def _passage_tokens(passage: Passage) -> list[str]:
    """Index title and file name twice so headings and names weigh more."""
    title_tokens = tokenize(f"{passage.title} {Path(passage.source).stem}")
    return [*title_tokens, *title_tokens, *tokenize(passage.text)] or [passage.source]


def _prior(passage: Passage) -> float:
    """Prefer explanatory prose over tests and raw data for 'how/what' questions."""
    # Very short passages (one-line helpers) carry little explanation.
    length = min(1.0, 0.5 + len(passage.text.split()) / 60)
    if passage.source.startswith("tests/"):
        return 0.6 * length
    return {"docs": 1.25, "code": 1.0, "text": 0.8}[passage.kind] * length
