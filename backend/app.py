"""FastAPI routes for hardware, models, background jobs, agents, and knowledge."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import or_, select, text
from sqlalchemy.orm import Session
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.workflows.graph import execute_task
from backend.jobs import JobManager, JobQueueFullError
from backend.schemas import (
    AgentTaskRequest,
    FineTuningRequest,
    GPTTrainingRequest,
    JobAccepted,
    JobResponse,
    KnowledgeDocumentCreate,
    KnowledgeDocumentResponse,
    ModelGenerationRequest,
)
from database.base import Base
from database.models import JobRecord, KnowledgeDocument
from database.session import make_engine, make_session_factory
from fine_tuning.config import FineTuningConfig
from fine_tuning.model_loading import is_model_cached
from fine_tuning.training.pipeline import run_finetuning
from llm.hardware import detect_hardware
from llm.model import GPTLanguageModel
from llm.model_card import describe_checkpoint
from llm.model_interface import (
    CustomGPTBackend,
    FineTunedBackend,
    ModelConfig,
    ModelInputError,
    PretrainedBackend,
)
from llm.training.data import load_token_ids, split_token_ids
from llm.training.loop import train_model

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_DESCRIPTIONS = [
    {
        "name": "planner",
        "responsibility": "Create a structured, bounded execution plan.",
    },
    {
        "name": "researcher",
        "responsibility": "Find source-attributed evidence in the approved workspace.",
    },
    {
        "name": "analyst",
        "responsibility": "Separate sourced observations, limitations, and optional model output.",
    },
    {
        "name": "document",
        "responsibility": "Draft a Markdown report and save only with explicit approval.",
    },
    {
        "name": "reviewer",
        "responsibility": "Check report structure and completeness.",
    },
]
LOCAL_BROWSER_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}


VERIFICATION_NOTE = (
    "Model output is not independently verified. Check important claims against "
    "reliable sources."
)


def _iso_utc(value: datetime) -> str:
    """ISO-8601 with an explicit UTC offset.

    SQLite does not keep timezone information, so stored UTC timestamps come
    back naive; without an offset browsers would misread them as local time.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _env_list(name: str) -> set[str]:
    """Read a comma-separated environment variable (used by container deploys)."""
    return {item.strip() for item in os.environ.get(name, "").split(",") if item.strip()}


def _sse(event: str, payload: dict[str, Any]) -> str:
    """Format one Server-Sent Events message."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _job_response(job: JobRecord) -> dict[str, Any]:
    return {
        "id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "request": job.request,
        "progress": job.progress,
        "result": job.result,
        "error": job.error,
        "created_at": _iso_utc(job.created_at),
        "updated_at": _iso_utc(job.updated_at),
    }


def _accepted(job: JobRecord) -> JobAccepted:
    return JobAccepted(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        status_url=f"/api/jobs/{job.id}",
    )


def create_app(
    database_url: str | None = None,
    *,
    project_root: str | Path | None = None,
    agent_runner: Callable[..., dict[str, Any]] | None = None,
) -> FastAPI:
    """Create an app instance, optionally isolated for tests or local deployment."""
    root = Path(project_root).expanduser().resolve() if project_root else PROJECT_ROOT
    engine = make_engine(database_url, root)
    sessions = make_session_factory(engine)
    runner = agent_runner or execute_task
    jobs = JobManager(sessions)
    allowed_origins = LOCAL_BROWSER_ORIGINS | _env_list("NEXUS_ALLOWED_ORIGINS")
    allowed_hosts = {"127.0.0.1", "localhost"} | _env_list("NEXUS_ALLOWED_HOSTS")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        Base.metadata.create_all(engine)
        jobs.fail_interrupted_jobs()
        yield
        jobs.shutdown()
        engine.dispose()

    app = FastAPI(
        title="NEXUS AI API",
        version="0.1.0",
        description="Local model training, inference, and agent workflow services.",
        lifespan=lifespan,
    )
    app.state.job_manager = jobs
    app.state.project_root = root
    app.state.session_factory = sessions
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=sorted(allowed_hosts),
    )

    @app.middleware("http")
    async def protect_local_api(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin is not None and origin not in allowed_origins:
            response = JSONResponse(
                status_code=403,
                content={"detail": "Requests from this browser origin are not allowed."},
            )
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def get_db(request: Request):
        with request.app.state.session_factory() as session:
            yield session

    def find_job(job_id: str, expected_type: str | None = None) -> JobRecord:
        job = jobs.get(job_id)
        if job is None or (expected_type is not None and job.job_type != expected_type):
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    def submit_job(
        job_type: str, payload: dict[str, Any], worker: Callable[..., dict[str, Any]]
    ) -> JobRecord:
        try:
            return jobs.submit(job_type, payload, worker)
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.get("/api/health")
    def health(session: Session = Depends(get_db)) -> dict[str, str]:
        try:
            session.execute(text("SELECT 1"))
        except Exception as exc:
            LOGGER.exception("Database health check failed")
            raise HTTPException(status_code=503, detail="Database unavailable.") from exc
        return {"status": "ok", "database": "connected"}

    @app.get("/api/system")
    def system_information() -> dict[str, Any]:
        return detect_hardware()

    @app.get("/api/models")
    def model_information() -> dict[str, Any]:
        config_path = root / "configs" / "model.json"
        configured_provider: str | None = None
        checkpoint_available = False
        checkpoint_id: str | None = None
        if config_path.is_file():
            try:
                configured = ModelConfig.from_json(config_path)
                configured_provider = configured.provider
                checkpoint = Path(
                    configured.checkpoint_path or "llm/checkpoints/tiny_gpt.pt"
                )
                if not checkpoint.is_absolute():
                    checkpoint = root / checkpoint
                checkpoint_id = str(checkpoint.resolve())
                checkpoint_available = checkpoint.is_file()
            except (OSError, ValueError) as exc:
                raise HTTPException(
                    status_code=503, detail=f"Model configuration is invalid: {exc}"
                ) from exc
        fine_config_path = root / "configs" / "fine_tuning.json"
        adapter_available = False
        base_model: str | None = None
        pretrained_available = False
        pretrained_model_id: str | None = None
        available_adapters: list[dict[str, str]] = []
        if fine_config_path.is_file():
            try:
                fine_config = FineTuningConfig.from_json(fine_config_path)
            except (OSError, TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=503, detail=f"Fine-tuning configuration is invalid: {exc}"
                ) from exc
            pretrained_model_id = fine_config.model_name_or_path
            pretrained_available = is_model_cached(pretrained_model_id)
            base_model = pretrained_model_id
            adapter = Path(fine_config.output_dir)
            if not adapter.is_absolute():
                adapter = root / adapter
            adapter_available = (adapter / "adapter_config.json").is_file()
            base_model = f"{base_model} with adapter {adapter.resolve()}"
            adapters_root = root / "fine_tuning" / "adapters"
            if adapters_root.is_dir():
                available_adapters = [
                    {
                        "path": child.relative_to(root).as_posix(),
                        "model_id": (
                            f"{fine_config.model_name_or_path} with adapter "
                            f"{child.resolve()}"
                        ),
                    }
                    for child in adapters_root.iterdir()
                    if child.is_dir() and (child / "adapter_config.json").is_file()
                ]
        custom_details: dict[str, Any] = {}
        if checkpoint_available and checkpoint_id:
            try:
                custom_details = describe_checkpoint(checkpoint_id)
            except Exception:  # a corrupt checkpoint should not break the catalog
                LOGGER.exception("Could not read checkpoint metadata")
        return {
            "configured_provider": configured_provider,
            "models": [
                {
                    "provider": "custom_gpt",
                    "model_type": "custom",
                    "model_id": checkpoint_id,
                    "available": checkpoint_available,
                    "details": custom_details,
                },
                {
                    "provider": "pretrained",
                    "model_type": "pretrained",
                    "model_id": pretrained_model_id,
                    "available": pretrained_available,
                    "details": {
                        "architecture": "LLaMA-style decoder (Hugging Face)",
                        "parameters": 134_515_008,
                        "context_tokens": 8192,
                        "license": "Apache-2.0",
                        "trained_on": "Pretrained by Hugging Face (not by this project)",
                    }
                    if pretrained_model_id == "HuggingFaceTB/SmolLM2-135M-Instruct"
                    else {},
                },
                {
                    "provider": "fine_tuned",
                    "model_type": "fine_tuned",
                    "model_id": base_model,
                    "available": adapter_available,
                },
                {
                    "provider": "external",
                    "model_type": "external",
                    "available": False,
                    "reason": "No external model adapter is configured in the API.",
                },
            ],
            "fine_tuned_adapters": available_adapters,
        }

    def sampling_settings(body: ModelGenerationRequest) -> dict[str, Any]:
        return {
            "max_new_tokens": body.max_new_tokens,
            "temperature": body.temperature,
            "top_k": body.top_k,
            "top_p": body.top_p,
            "repetition_penalty": body.repetition_penalty,
        }

    def build_model(body: ModelGenerationRequest) -> Any:
        """Validate a generation request and return the selected local backend."""
        if body.provider != "fine_tuned" and body.adapter_path is not None:
            raise HTTPException(
                status_code=422,
                detail="adapter_path is only valid for fine_tuned models.",
            )
        if body.provider == "custom_gpt":
            configured = ModelConfig.from_json(root / "configs" / "model.json")
            checkpoint = Path(
                configured.checkpoint_path or "llm/checkpoints/tiny_gpt.pt"
            ).expanduser()
            if not checkpoint.is_absolute():
                checkpoint = root / checkpoint
            if not checkpoint.is_file():
                raise HTTPException(
                    status_code=409,
                    detail="The custom GPT checkpoint is unavailable.",
                )
            settings = ModelConfig(
                provider="custom_gpt",
                checkpoint_path=str(checkpoint),
                **sampling_settings(body),
            )
            return CustomGPTBackend(settings, checkpoint)
        fine_config_path = root / "configs" / "fine_tuning.json"
        fine_config = FineTuningConfig.from_json(fine_config_path)
        if body.provider == "pretrained":
            settings = ModelConfig(
                provider="pretrained",
                model_id=fine_config.model_name_or_path,
                fine_tuning_config_path=str(fine_config_path),
                **sampling_settings(body),
            )
            return PretrainedBackend(settings, fine_config_path, allow_download=False)
        configured_adapter = Path(body.adapter_path or fine_config.output_dir).expanduser()
        adapter_path = (
            configured_adapter
            if configured_adapter.is_absolute()
            else root / configured_adapter
        )
        adapter_path = adapter_path.resolve(strict=True)
        adapters_root = (root / "fine_tuning" / "adapters").resolve()
        if adapters_root not in adapter_path.parents:
            raise HTTPException(
                status_code=403,
                detail="Fine-tuned adapters must be inside fine_tuning/adapters.",
            )
        if not (adapter_path / "adapter_config.json").is_file():
            raise HTTPException(
                status_code=404, detail="Adapter configuration was not found."
            )
        settings = ModelConfig(
            provider="fine_tuned",
            fine_tuning_config_path=str(fine_config_path),
            adapter_path=str(adapter_path),
            **sampling_settings(body),
        )
        return FineTunedBackend(
            settings, fine_config_path, adapter_path, allow_download=False
        )

    def run_generation(body: ModelGenerationRequest) -> tuple[Any, str]:
        model = build_model(body)
        if body.provider in {"pretrained", "fine_tuned"} and body.messages:
            text = model.generate_messages([m.model_dump() for m in body.messages])
        else:
            text = model.generate(body.prompt)
        return model, text

    def translate_model_errors(action: Callable[[], Any]) -> Any:
        try:
            return action()
        except HTTPException:
            raise
        except ModelInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            LOGGER.exception("Text generation request failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/models/generate")
    def generate_text(body: ModelGenerationRequest) -> dict[str, Any]:
        def action() -> dict[str, Any]:
            started = time.perf_counter()
            model, generated_text = run_generation(body)
            if not generated_text.strip():
                raise RuntimeError("The selected model returned an empty response.")
            return {
                "model": model.info.model_dump(),
                "text": generated_text,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "unverified": True,
                "verification_note": VERIFICATION_NOTE,
            }

        return translate_model_errors(action)

    @app.post("/api/models/generate/stream")
    def stream_text(body: ModelGenerationRequest) -> StreamingResponse:
        """Stream generated text as Server-Sent Events.

        Events: ``token`` (``{"text": ...}``) for each chunk, then ``done``
        with model identity, timing, and throughput, or ``error``.
        """
        model = translate_model_errors(lambda: build_model(body))
        if body.provider in {"pretrained", "fine_tuned"} and body.messages:
            chunks = lambda: model.stream_messages(  # noqa: E731
                [m.model_dump() for m in body.messages]
            )
        elif hasattr(model, "stream"):
            chunks = lambda: model.stream(body.prompt)  # noqa: E731
        elif hasattr(model, "stream_messages"):
            chunks = lambda: model.stream_messages(  # noqa: E731
                [{"role": "user", "content": body.prompt}]
            )
        else:
            chunks = lambda: iter([model.generate(body.prompt)])  # noqa: E731

        def events():
            started = time.perf_counter()
            first_chunk_at: float | None = None
            count = 0
            try:
                for chunk in chunks():
                    if first_chunk_at is None:
                        first_chunk_at = time.perf_counter()
                    count += 1
                    yield _sse("token", {"text": chunk})
                elapsed = time.perf_counter() - started
                yield _sse(
                    "done",
                    {
                        "model": model.info.model_dump(),
                        "chunks": count,
                        "latency_ms": round(elapsed * 1000, 1),
                        "time_to_first_token_ms": round(
                            ((first_chunk_at or time.perf_counter()) - started) * 1000, 1
                        ),
                        "chunks_per_second": round(count / elapsed, 2) if elapsed else 0.0,
                        "unverified": True,
                        "verification_note": VERIFICATION_NOTE,
                    },
                )
            except Exception as exc:  # stream already started: report in-band
                LOGGER.exception("Streaming generation failed")
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/gpt/train", response_model=JobAccepted, status_code=202)
    def start_gpt_training(
        body: GPTTrainingRequest, request: Request
    ) -> JobAccepted:
        settings = body.model_dump()
        root_path: Path = request.app.state.project_root
        checkpoint_name = f"api-{uuid4()}.pt"

        def worker(progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
            dataset_path = root_path / "datasets" / "sample_corpus.txt"
            token_ids = load_token_ids(dataset_path)
            training_config = body.training.to_config()
            train_tokens, validation_tokens = split_token_ids(
                token_ids, training_config.validation_fraction
            )
            model_config = body.model.to_config()
            torch.manual_seed(training_config.seed)
            model = GPTLanguageModel(model_config)
            checkpoint = root_path / "llm" / "checkpoints" / checkpoint_name
            history = train_model(
                model,
                train_tokens,
                validation_tokens,
                training_config,
                device="cuda" if torch.cuda.is_available() else "cpu",
                checkpoint_path=checkpoint,
                progress_callback=progress,
            )
            return {
                "checkpoint": checkpoint.relative_to(root_path).as_posix(),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "history": history,
            }

        job = submit_job("gpt_training", settings, worker)
        return _accepted(job)

    @app.get("/api/gpt/training/{job_id}", response_model=JobResponse)
    def gpt_training_status(job_id: str) -> dict[str, Any]:
        return _job_response(find_job(job_id, "gpt_training"))

    @app.post("/api/finetuning/train", response_model=JobAccepted, status_code=202)
    def start_finetuning(body: FineTuningRequest, request: Request) -> JobAccepted:
        root_path: Path = request.app.state.project_root
        payload = body.model_dump()
        adapter_name = f"api-{uuid4()}"

        def worker(progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
            config = FineTuningConfig.from_json(
                root_path / "configs" / "fine_tuning.json"
            )
            output_path = (
                root_path
                / "fine_tuning"
                / "adapters"
                / adapter_name
            )
            config = replace(
                config,
                use_4bit=body.use_4bit,
                output_dir=str(output_path),
            )
            return run_finetuning(
                config,
                allow_download=body.allow_model_download,
                progress_callback=progress,
            )

        job = submit_job("fine_tuning", payload, worker)
        return _accepted(job)

    @app.get("/api/finetuning/{job_id}", response_model=JobResponse)
    def finetuning_status(job_id: str) -> dict[str, Any]:
        return _job_response(find_job(job_id, "fine_tuning"))

    @app.post("/api/agents/tasks", response_model=JobAccepted, status_code=202)
    def submit_agent_task(
        body: AgentTaskRequest, request: Request
    ) -> JobAccepted:
        root_path: Path = request.app.state.project_root
        payload = body.model_dump()

        def worker(_: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
            model = None
            if body.use_configured_model:
                from llm.model_interface import load_text_model

                model = load_text_model(
                    root_path / "configs" / "model.json", project_root=root_path
                )
            result = runner(
                body.task,
                workspace=root_path,
                approval_granted=body.approve_write,
                history_path=root_path / "memory" / "task_history.sqlite3",
                model=model,
            )
            return {
                "task_id": result["task_id"],
                "final_response": result["final_response"],
                "review": result["review"].model_dump(),
                "saved_path": result.get("saved_path"),
                "execution_log": result["execution_log"],
            }

        job = submit_job("agent_task", payload, worker)
        return _accepted(job)

    @app.get("/api/agents/tasks/{job_id}", response_model=JobResponse)
    def agent_task_status(job_id: str) -> dict[str, Any]:
        return _job_response(find_job(job_id, "agent_task"))

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    def job_status(job_id: str) -> dict[str, Any]:
        return _job_response(find_job(job_id))

    @app.get("/api/history", response_model=list[JobResponse])
    def task_history(
        limit: int = Query(default=20, ge=1, le=100),
        session: Session = Depends(get_db),
    ) -> list[dict[str, Any]]:
        jobs_query = select(JobRecord).order_by(JobRecord.created_at.desc()).limit(limit)
        return [_job_response(job) for job in session.scalars(jobs_query)]

    @app.get("/api/agents")
    def agents() -> list[dict[str, str]]:
        return AGENT_DESCRIPTIONS

    @app.get("/api/knowledge", response_model=list[KnowledgeDocumentResponse])
    def list_knowledge(
        query: str | None = Query(default=None, max_length=200),
        limit: int = Query(default=20, ge=1, le=100),
        session: Session = Depends(get_db),
    ) -> list[KnowledgeDocumentResponse]:
        statement = select(KnowledgeDocument)
        if query:
            pattern = f"%{query}%"
            statement = statement.where(
                or_(
                    KnowledgeDocument.title.ilike(pattern),
                    KnowledgeDocument.content.ilike(pattern),
                )
            )
        statement = statement.order_by(KnowledgeDocument.created_at.desc()).limit(
            limit
        )
        return [
            KnowledgeDocumentResponse(
                id=item.id,
                title=item.title,
                content=item.content,
                created_at=_iso_utc(item.created_at),
            )
            for item in session.scalars(statement)
        ]

    @app.post(
        "/api/knowledge",
        response_model=KnowledgeDocumentResponse,
        status_code=201,
    )
    def add_knowledge(
        body: KnowledgeDocumentCreate, session: Session = Depends(get_db)
    ) -> KnowledgeDocumentResponse:
        document = KnowledgeDocument(title=body.title, content=body.content)
        session.add(document)
        session.commit()
        session.refresh(document)
        return KnowledgeDocumentResponse(
            id=document.id,
            title=document.title,
            content=document.content,
            created_at=_iso_utc(document.created_at),
        )

    @app.delete("/api/knowledge/{document_id}", status_code=204)
    def delete_knowledge(
        document_id: str, session: Session = Depends(get_db)
    ) -> None:
        document = session.get(KnowledgeDocument, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Knowledge document not found.")
        session.delete(document)
        session.commit()

    return app


app = create_app()
