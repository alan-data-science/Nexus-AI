"""Single-worker background queue with persistent status and error reporting."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from database.models import JobRecord

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], None]
JobWorker = Callable[[ProgressCallback], dict[str, Any]]


class JobQueueFullError(RuntimeError):
    """Raised when the bounded local worker queue has reached its limit."""


class JobManager:
    """Run long operations off the API request threads and retain their state."""

    def __init__(
        self,
        sessions: sessionmaker,
        max_workers: int = 1,
        max_pending_jobs: int = 10,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be greater than zero.")
        if max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be greater than zero.")
        self._sessions = sessions
        self._max_pending_jobs = max_pending_jobs
        self._submission_lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="nexus-job"
        )

    def submit(
        self, job_type: str, request: dict[str, Any], worker: JobWorker
    ) -> JobRecord:
        """Persist a queued job, then schedule it on the background executor."""
        with self._submission_lock:
            with self._sessions() as session:
                pending_count = session.scalar(
                    select(func.count())
                    .select_from(JobRecord)
                    .where(JobRecord.status.in_(("queued", "running")))
                )
                if (pending_count or 0) >= self._max_pending_jobs:
                    raise JobQueueFullError(
                        f"The local job queue is full ({self._max_pending_jobs} "
                        "queued or running jobs). Wait for a job to finish and retry."
                    )

                job = JobRecord(
                    id=str(uuid4()),
                    job_type=job_type,
                    status="queued",
                    request=request,
                    progress={},
                )
                session.add(job)
                session.commit()
                session.refresh(job)
                queued = self._snapshot(job)
            try:
                self._executor.submit(self._run, job.id, worker)
            except RuntimeError as exc:
                self._update(
                    job.id,
                    status="failed",
                    error="The job could not be scheduled because the service is shutting down.",
                )
                raise RuntimeError("The job worker is shutting down.") from exc
        return queued

    def get(self, job_id: str) -> JobRecord | None:
        with self._sessions() as session:
            job = session.get(JobRecord, job_id)
            return self._snapshot(job) if job is not None else None

    def fail_interrupted_jobs(self) -> None:
        """Mark work from a previous process as interrupted instead of stuck."""
        with self._sessions() as session:
            interrupted = session.scalars(
                select(JobRecord).where(JobRecord.status.in_(("queued", "running")))
            )
            for job in interrupted:
                job.status = "failed"
                job.error = "Service restarted before this job completed."
                job.updated_at = datetime.now(timezone.utc)
            session.commit()

    def _run(self, job_id: str, worker: JobWorker) -> None:
        self._update(job_id, status="running")
        try:
            result = worker(lambda progress: self._update(job_id, progress=progress))
            self._update(job_id, status="completed", result=result)
        except Exception as exc:
            LOGGER.exception("Background job %s failed", job_id)
            self._update(job_id, status="failed", error=str(exc))

    def _update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._sessions() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                LOGGER.error("Cannot update missing background job %s", job_id)
                return
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = progress
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            job.updated_at = datetime.now(timezone.utc)
            session.commit()

    @staticmethod
    def _snapshot(job: JobRecord) -> JobRecord:
        """Return a detached record so callers do not depend on session lifetime."""
        return JobRecord(
            id=job.id,
            job_type=job.job_type,
            status=job.status,
            request=job.request,
            progress=job.progress,
            result=job.result,
            error=job.error,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )

    def shutdown(self) -> None:
        """Stop accepting work and allow active jobs to finish."""
        self._executor.shutdown(wait=False, cancel_futures=True)
