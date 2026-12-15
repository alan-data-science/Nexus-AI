"""Database engine and session factory configuration."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_engine(database_url: str | None = None, project_root: str | Path | None = None) -> Engine:
    """Create a SQLite or PostgreSQL engine without opening a connection."""
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    url = database_url or os.environ.get(
        "NEXUS_DATABASE_URL",
        f"sqlite:///{(root / 'memory' / 'nexus.sqlite3').as_posix()}",
    )
    parsed = make_url(url)
    connect_args: dict[str, object] = {}
    if parsed.get_backend_name() == "sqlite":
        if parsed.database and parsed.database != ":memory:":
            db_path = Path(parsed.database)
            if not db_path.is_absolute():
                db_path = root / db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            url = parsed.set(database=str(db_path)).render_as_string(
                hide_password=False
            )
        connect_args["check_same_thread"] = False
    elif parsed.get_backend_name() == "postgresql":
        if parsed.drivername == "postgresql":
            url = parsed.set(drivername="postgresql+psycopg").render_as_string(
                hide_password=False
            )
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the supplied engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
