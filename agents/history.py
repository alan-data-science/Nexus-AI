"""Persistent SQLite task execution history for local agent workflows."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class TaskHistory:
    """Store and retrieve workflow requests, results, and execution events."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS task_history (
                    task_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    request TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result TEXT NOT NULL,
                    execution_log TEXT NOT NULL
                )
                """
            )

    def record(
        self,
        task_id: str,
        request: str,
        status: str,
        result: str,
        execution_log: list[dict[str, Any]],
    ) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                INSERT INTO task_history
                    (task_id, request, status, result, execution_log)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    request,
                    status,
                    result,
                    json.dumps(execution_log),
                ),
            )

    def get(self, task_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM task_history WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["execution_log"] = json.loads(result["execution_log"])
        return result

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM task_history ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        results = [dict(row) for row in rows]
        for result in results:
            result["execution_log"] = json.loads(result["execution_log"])
        return results
