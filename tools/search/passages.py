"""Split workspace files into self-contained passages for retrieval.

Retrieving whole passages (a documentation section, a function with its
docstring) instead of single lines gives the reader enough context to explain
something, which is the standard chunking step of a RAG pipeline.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Passage:
    source: str
    start_line: int
    end_line: int
    title: str
    text: str
    kind: str  # "docs", "code", or "text"


def _trim(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    while lines and not lines[0][1].strip():
        lines = lines[1:]
    while lines and not lines[-1][1].strip():
        lines = lines[:-1]
    return lines


def _emit(source: str, title: str, lines: list[tuple[int, str]], kind: str) -> Passage | None:
    lines = _trim(lines)
    if not lines or not any(text.strip() for _, text in lines):
        return None
    return Passage(
        source=source,
        start_line=lines[0][0],
        end_line=lines[-1][0],
        title=title,
        text="\n".join(text.rstrip() for _, text in lines),
        kind=kind,
    )


def chunk_markdown(source: str, content: str, max_lines: int = 14) -> list[Passage]:
    """One passage per section, split on paragraph breaks when sections are long."""
    passages: list[Passage] = []
    headings: list[str] = []
    section: list[tuple[int, str]] = []
    in_fence = False

    def flush() -> None:
        title = " > ".join(headings) or source
        group: list[tuple[int, str]] = []
        paragraph: list[tuple[int, str]] = []
        for number, line in section + [(0, "")]:
            paragraph.append((number, line))
            if line.strip() or number == 0:
                continue
            if len(group) + len(paragraph) > max_lines and group:
                if passage := _emit(source, title, group, "docs"):
                    passages.append(passage)
                group = []
            group.extend(paragraph)
            paragraph = []
        group.extend(paragraph[:-1])
        if passage := _emit(source, title, group, "docs"):
            passages.append(passage)
        section.clear()

    for number, line in enumerate(content.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            headings[:] = headings[: level - 1] + [match.group(2).strip()]
            continue
        section.append((number, line))
    flush()
    return passages


def chunk_python(source: str, content: str, max_lines: int = 40) -> list[Passage]:
    """Module docstring, then each class header and each function body."""
    lines = content.splitlines()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return chunk_text(source, content, kind="code")
    passages: list[Passage] = []
    docstring = ast.get_docstring(tree)
    if docstring:
        passages.append(
            Passage(source, 1, len(docstring.splitlines()), f"{source} (module)", docstring, "code")
        )

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                name = f"{prefix}{child.name}"
                start = child.decorator_list[0].lineno if child.decorator_list else child.lineno
                end = child.end_lineno or child.lineno
                if isinstance(child, ast.ClassDef):
                    methods = [
                        item.lineno for item in child.body
                        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                    ]
                    if methods:
                        end = min(methods) - 1
                    title = f"class {name}"
                else:
                    title = f"def {name}()"
                end = min(end, start + max_lines - 1)
                numbered = [(n, lines[n - 1]) for n in range(start, end + 1)]
                if passage := _emit(source, title, numbered, "code"):
                    passages.append(passage)
                walk(child, f"{name}.")

    walk(tree, "")
    return passages


def chunk_text(source: str, content: str, window: int = 12, kind: str = "text") -> list[Passage]:
    """Fixed windows for plain text and JSON."""
    lines = content.splitlines()
    passages = []
    for start in range(0, len(lines), window):
        numbered = [(start + offset + 1, line) for offset, line in enumerate(lines[start : start + window])]
        if passage := _emit(source, source, numbered, kind):
            passages.append(passage)
    return passages


def chunk_file(source: str, content: str) -> list[Passage]:
    suffix = source.rsplit(".", 1)[-1].lower()
    if suffix == "md":
        return chunk_markdown(source, content)
    if suffix == "py":
        return chunk_python(source, content)
    return chunk_text(source, content)
