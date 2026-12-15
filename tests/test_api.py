"""Tests for API validation, persistence, and non-blocking job execution."""

import json
import time
from threading import Event
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agents.schemas import ReviewResult
from backend.app import create_app
from database.models import JobRecord
from fine_tuning.config import FineTuningConfig
from llm.model_interface import ModelInputError


def _client(tmp_path, *, agent_runner=None) -> TestClient:
    return TestClient(
        create_app(
            database_url=f"sqlite:///{(tmp_path / 'api.sqlite3').as_posix()}",
            project_root=tmp_path,
            agent_runner=agent_runner,
        ),
        base_url="http://127.0.0.1",
    )


def test_health_models_agents_and_knowledge_endpoints(tmp_path) -> None:
    with _client(tmp_path) as client:
        assert client.get("/api/health").json() == {
            "status": "ok",
            "database": "connected",
        }
        assert client.get("/api/models").json()["configured_provider"] is None
        assert len(client.get("/api/agents").json()) == 5

        created = client.post(
            "/api/knowledge",
            json={"title": "Attention", "content": "Causal attention masks future tokens."},
        )
        assert created.status_code == 201
        document_id = created.json()["id"]
        assert len(client.get("/api/knowledge", params={"query": "future"}).json()) == 1
        assert client.delete(f"/api/knowledge/{document_id}").status_code == 204
        assert client.get("/api/knowledge").json() == []


def test_local_api_rejects_untrusted_origins_and_hosts(tmp_path) -> None:
    with _client(tmp_path) as client:
        rejected_origin = client.get(
            "/api/health", headers={"Origin": "https://untrusted.example"}
        )
        rejected_host = client.get(
            "/api/health", headers={"Host": "untrusted.example"}
        )
        allowed_origin = client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:5173"}
        )

    assert rejected_origin.status_code == 403
    assert rejected_host.status_code == 400
    assert allowed_origin.status_code == 200
    assert allowed_origin.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert allowed_origin.headers["cache-control"] == "no-store"
    assert allowed_origin.headers["x-content-type-options"] == "nosniff"


def test_gpt_training_is_queued_and_records_progress_and_checkpoint(tmp_path) -> None:
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "sample_corpus.txt").write_text(
        "NEXUS trains a small decoder transformer. " * 20,
        encoding="utf-8",
    )
    payload = {
        "model": {
            "vocab_size": 256,
            "max_seq_len": 8,
            "n_layers": 1,
            "n_heads": 1,
            "d_model": 8,
            "d_ff": 16,
            "dropout": 0.0,
        },
        "training": {
            "batch_size": 1,
            "max_steps": 1,
            "learning_rate": 0.0003,
            "weight_decay": 0.0,
            "validation_fraction": 0.2,
            "eval_interval": 1,
            "eval_batches": 1,
            "seed": 3,
        },
    }

    with _client(tmp_path) as client:
        response = client.post("/api/gpt/train", json=payload)
        assert response.status_code == 202
        job_id = response.json()["id"]

        deadline = time.monotonic() + 15
        status = {}
        while time.monotonic() < deadline:
            status = client.get(f"/api/gpt/training/{job_id}").json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert status["status"] == "completed", status
        assert status["progress"]["step"] == 1
        checkpoint = tmp_path / status["result"]["checkpoint"]
        assert checkpoint.is_file()
        assert client.get("/api/history").json()[0]["id"] == job_id


def test_agent_task_returns_before_background_work_finishes(tmp_path) -> None:
    started = Event()
    release = Event()

    def slow_agent(task, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return {
            "task_id": "recorded-task",
            "final_response": f"Completed: {task}",
            "review": ReviewResult(passed=True, issues=[]),
            "saved_path": None,
            "execution_log": [{"agent": "workflow", "message": "done"}],
        }

    with _client(tmp_path, agent_runner=slow_agent) as client:
        response = client.post(
            "/api/agents/tasks",
            json={"task": "Summarize local evidence.", "approve_write": False},
        )
        assert response.status_code == 202
        job_id = response.json()["id"]
        assert started.wait(timeout=2)
        assert client.get(f"/api/agents/tasks/{job_id}").json()["status"] == "running"
        release.set()

        deadline = time.monotonic() + 5
        status = {}
        while time.monotonic() < deadline:
            status = client.get(f"/api/agents/tasks/{job_id}").json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert status["status"] == "completed"
        assert status["result"]["final_response"] == "Completed: Summarize local evidence."


def test_agent_job_queue_rejects_work_beyond_its_capacity(tmp_path) -> None:
    started = Event()
    release = Event()

    def blocked_agent(task, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return {
            "task_id": task,
            "final_response": f"Completed: {task}",
            "review": ReviewResult(passed=True, issues=[]),
            "saved_path": None,
            "execution_log": [],
        }

    with _client(tmp_path, agent_runner=blocked_agent) as client:
        accepted_ids = []
        for index in range(10):
            response = client.post(
                "/api/agents/tasks",
                json={"task": f"Task {index}"},
            )
            assert response.status_code == 202
            accepted_ids.append(response.json()["id"])

        assert started.wait(timeout=2)
        overflow = client.post(
            "/api/agents/tasks",
            json={"task": "Queue overflow"},
        )
        release.set()

        assert overflow.status_code == 429
        assert "queue is full" in overflow.json()["detail"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            statuses = [
                client.get(f"/api/agents/tasks/{job_id}").json()["status"]
                for job_id in accepted_ids
            ]
            if all(status == "completed" for status in statuses):
                break
            time.sleep(0.02)

    assert statuses == ["completed"] * 10


def test_failed_background_agent_job_exposes_error(tmp_path) -> None:
    def failing_agent(task, **kwargs):
        raise RuntimeError("agent execution failed")

    with _client(tmp_path, agent_runner=failing_agent) as client:
        response = client.post(
            "/api/agents/tasks",
            json={"task": "Run a task."},
        )
        job_id = response.json()["id"]

        deadline = time.monotonic() + 5
        status = {}
        while time.monotonic() < deadline:
            status = client.get(f"/api/agents/tasks/{job_id}").json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert status["status"] == "failed"
        assert status["error"] == "agent execution failed"


def test_invalid_training_model_is_rejected_before_enqueue(tmp_path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/api/gpt/train",
            json={
                "model": {"d_model": 15, "n_heads": 4},
                "training": {"max_steps": 1},
            },
        )

    assert response.status_code == 422


def test_jobs_left_active_by_a_restart_are_marked_failed(tmp_path) -> None:
    database_url = f"sqlite:///{(tmp_path / 'api.sqlite3').as_posix()}"
    first_app = create_app(database_url=database_url, project_root=tmp_path)
    with TestClient(first_app, base_url="http://127.0.0.1"):
        with first_app.state.session_factory() as session:
            session.add(
                JobRecord(
                    id="interrupted-job",
                    job_type="gpt_training",
                    status="running",
                    request={},
                    progress={"step": 3},
                )
            )
            session.commit()

    with TestClient(
        create_app(database_url=database_url, project_root=tmp_path),
        base_url="http://127.0.0.1",
    ) as client:
        status = client.get("/api/jobs/interrupted-job").json()

    assert status["status"] == "failed"
    assert "restarted" in status["error"]


def test_finetuned_inference_rejects_adapter_paths_outside_workspace(tmp_path) -> None:
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    fine_config = FineTuningConfig().to_dict()
    fine_config["output_dir"] = "fine_tuning/adapters/default"
    (configs_dir / "fine_tuning.json").write_text(
        json.dumps(fine_config), encoding="utf-8"
    )
    outside_adapter = tmp_path / "outside-adapter"
    outside_adapter.mkdir()

    with _client(tmp_path) as client:
        response = client.post(
            "/api/models/generate",
            json={
                "provider": "fine_tuned",
                "prompt": "Explain attention.",
                "adapter_path": str(outside_adapter),
            },
        )

    assert response.status_code == 403


def test_pretrained_chat_uses_local_backend_with_bounded_context(
    tmp_path, monkeypatch
) -> None:
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "fine_tuning.json").write_text(
        json.dumps(FineTuningConfig().to_dict()), encoding="utf-8"
    )
    received_messages = []

    class FakePretrainedBackend:
        def __init__(self, config, fine_tuning_config_path, *, allow_download):
            assert config.provider == "pretrained"
            assert allow_download is False
            self.info = SimpleNamespace(
                model_dump=lambda: {
                    "provider": "pretrained",
                    "model_type": "pretrained",
                    "model_id": config.model_id,
                }
            )

        def generate_messages(self, messages):
            received_messages.extend(messages)
            if messages[-1]["content"] == "context-too-long":
                raise ModelInputError("Conversation exceeds the model context limit.")
            return "AI is the study of systems that perform intelligent tasks."

        def generate(self, prompt):
            return f"Generated: {prompt}"

    monkeypatch.setattr("backend.app.PretrainedBackend", FakePretrainedBackend)
    with _client(tmp_path) as client:
        response = client.post(
            "/api/models/generate",
            json={
                "provider": "pretrained",
                "prompt": "Explain artificial intelligence.",
                "messages": [
                    {"role": "user", "content": "What is machine learning?"},
                    {"role": "assistant", "content": "A branch of AI."},
                    {"role": "user", "content": "Explain artificial intelligence."},
                ],
            },
        )
        context_error = client.post(
            "/api/models/generate",
            json={
                "provider": "pretrained",
                "prompt": "context-too-long",
                "messages": [{"role": "user", "content": "context-too-long"}],
            },
        )

    assert response.status_code == 200
    assert response.json()["model"]["model_type"] == "pretrained"
    assert response.json()["text"].startswith("AI is the study")
    assert response.json()["unverified"] is True
    assert "not independently verified" in response.json()["verification_note"]
    assert len(received_messages) == 4
    assert received_messages[0]["role"] == "user"
    assert received_messages[2]["content"] == "Explain artificial intelligence."
    assert context_error.status_code == 422
    assert "model context limit" in context_error.json()["detail"]


def test_timestamps_are_returned_with_explicit_utc_offset(tmp_path) -> None:
    with _client(tmp_path) as client:
        created = client.post(
            "/api/knowledge", json={"title": "Time", "content": "Timezone check."}
        ).json()
        listed = client.get("/api/knowledge").json()

    for stamp in (created["created_at"], listed[0]["created_at"]):
        assert stamp.endswith("+00:00")
