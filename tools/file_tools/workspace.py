"""Safe file access restricted to an explicitly selected workspace."""

from __future__ import annotations

from pathlib import Path


class ApprovalRequiredError(PermissionError):
    """Raised when a sensitive file write lacks explicit user approval."""


def resolve_workspace_path(workspace: str | Path, relative_path: str | Path) -> Path:
    """Resolve a workspace-relative path and reject traversal outside its root.

    Backslashes are treated as separators on every OS, so a Windows-style
    path such as ``docs\\notes.md`` or ``..\\secret`` means the same thing
    (and is checked the same way) on Linux, where ``\\`` is otherwise a
    legal filename character.
    """
    root = Path(workspace).expanduser().resolve(strict=True)
    normalized = str(relative_path).replace("\\", "/")
    candidate = (root / normalized).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError("Path must resolve inside the approved workspace.") from exc
    return candidate


def read_workspace_file(
    workspace: str | Path, relative_path: str | Path, max_bytes: int = 1_000_000
) -> str:
    """Read a UTF-8 text file under the workspace with a size limit."""
    path = resolve_workspace_path(workspace, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"Workspace file does not exist: {relative_path}")
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Workspace file exceeds the {max_bytes}-byte read limit.")
    return path.read_text(encoding="utf-8")


def write_workspace_file(
    workspace: str | Path,
    relative_path: str | Path,
    content: str,
    *,
    approval_granted: bool,
) -> Path:
    """Write UTF-8 text inside the workspace only after explicit approval."""
    if not approval_granted:
        raise ApprovalRequiredError(
            "Human approval is required before writing files."
        )
    path = resolve_workspace_path(workspace, relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = resolve_workspace_path(workspace, relative_path)
    path.write_text(content, encoding="utf-8")
    return path
