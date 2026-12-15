"""Tests for the modern architecture options, KV cache, sampling, training
schedule/resume, BM25 retrieval, and SSE streaming."""

import json
import math

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import create_app
from llm.checkpoints import load_checkpoint, save_checkpoint
from llm.inference import generate
from llm.inference.generation import sample_next_token
from llm.model import GPTConfig, GPTLanguageModel
from llm.training.config import TrainingConfig
from llm.training.loop import learning_rate_at, train_model
from tools.search.bm25 import BM25Index, tokenize
from tools.search.workspace_search import search_workspace

LEGACY = {}
MODERN = {
    "norm": "rmsnorm",
    "mlp": "swiglu",
    "position": "rope",
    "tie_embeddings": True,
    "bias": False,
}


def make_model(max_seq_len: int = 16, **overrides) -> GPTLanguageModel:
    torch.manual_seed(0)
    return GPTLanguageModel(
        GPTConfig(
            vocab_size=256,
            max_seq_len=max_seq_len,
            n_layers=2,
            n_heads=2,
            d_model=16,
            d_ff=32,
            dropout=0.0,
            **overrides,
        )
    ).eval()


@pytest.mark.parametrize("arch", [LEGACY, MODERN], ids=["gpt2", "llama"])
def test_kv_cache_logits_match_full_forward(arch) -> None:
    model = make_model(**arch)
    tokens = torch.randint(0, 256, (2, 10))

    full = model(tokens)
    cache = model.new_cache()
    prefix = model(tokens[:, :6], cache)
    steps = [model(tokens[:, i : i + 1], cache) for i in range(6, 10)]
    incremental = torch.cat([prefix, *steps], dim=1)

    torch.testing.assert_close(incremental, full, atol=1e-5, rtol=1e-4)
    assert cache.length == 10


def test_kv_cache_handles_multi_token_chunks_after_prefill() -> None:
    model = make_model(**MODERN)
    tokens = torch.randint(0, 256, (1, 12))

    cache = model.new_cache()
    first = model(tokens[:, :5], cache)
    second = model(tokens[:, 5:12], cache)

    torch.testing.assert_close(
        torch.cat([first, second], dim=1), model(tokens), atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("arch", [LEGACY, MODERN], ids=["gpt2", "llama"])
def test_cached_greedy_generation_matches_uncached_past_context_window(arch) -> None:
    model = make_model(max_seq_len=8, **arch)
    prompt = torch.tensor([[1, 2, 3]])

    cached = generate(model, prompt, max_new_tokens=20, top_k=1, use_cache=True)
    uncached = generate(model, prompt, max_new_tokens=20, top_k=1, use_cache=False)

    assert cached.shape == (1, 23)
    assert torch.equal(cached, uncached)


def test_modern_architecture_ties_embeddings_and_stays_causal() -> None:
    model = make_model(**MODERN)
    assert model.language_model_head.weight is model.token_embedding.weight
    assert not hasattr(model, "position_embedding")

    tokens = torch.randint(0, 256, (1, 8))
    changed = tokens.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 256
    torch.testing.assert_close(model(tokens)[:, :5], model(changed)[:, :5])


def test_modern_checkpoint_round_trips(tmp_path) -> None:
    model = make_model(**MODERN)
    path = tmp_path / "modern.pt"
    save_checkpoint(path, model)

    loaded, payload = load_checkpoint(path)

    assert payload["model_config"]["position"] == "rope"
    assert loaded.language_model_head.weight is loaded.token_embedding.weight
    tokens = torch.randint(0, 256, (1, 6))
    torch.testing.assert_close(loaded.eval()(tokens), model(tokens))


def test_legacy_config_without_new_fields_builds_original_layout() -> None:
    model = GPTLanguageModel(GPTConfig(vocab_size=256, max_seq_len=8, n_layers=1,
                                       n_heads=2, d_model=16, d_ff=32))
    keys = set(model.state_dict())
    assert "position_embedding.weight" in keys
    assert "blocks.0.feed_forward.network.0.weight" in keys
    assert "language_model_head.bias" in keys


def test_top_p_keeps_most_likely_token_and_tiny_top_p_is_greedy() -> None:
    logits = torch.tensor([[0.1, 3.0, 0.2, 2.9]])
    history = torch.tensor([[0]])
    picks = {
        int(sample_next_token(logits, history, top_p=1e-6)) for _ in range(20)
    }
    assert picks == {1}
    wider = {
        int(sample_next_token(logits, history, top_p=0.9)) for _ in range(200)
    }
    assert wider <= {1, 3}


def test_repetition_penalty_discourages_seen_tokens() -> None:
    logits = torch.tensor([[2.0, 1.9]])
    history = torch.tensor([[0, 0]])
    picks = [
        int(sample_next_token(logits, history, top_k=1, repetition_penalty=1.5))
        for _ in range(5)
    ]
    assert picks == [1] * 5


def test_warmup_then_cosine_learning_rate_schedule() -> None:
    config = TrainingConfig(max_steps=110, warmup_steps=10, learning_rate=1.0,
                            min_lr_ratio=0.1)
    assert learning_rate_at(5, config) == pytest.approx(0.5)
    assert learning_rate_at(10, config) == pytest.approx(1.0)
    assert learning_rate_at(60, config) == pytest.approx(0.1 + 0.9 * 0.5)
    assert learning_rate_at(110, config) == pytest.approx(0.1)
    constant = TrainingConfig(lr_schedule="constant", learning_rate=0.3)
    assert learning_rate_at(150, constant) == 0.3


def _training_setup():
    tokens = (torch.arange(400, dtype=torch.long) * 7) % 256
    return tokens[:320], tokens[320:]


def test_checkpoint_manifest_and_resume_continue_from_saved_step(tmp_path) -> None:
    train_tokens, validation_tokens = _training_setup()
    config = TrainingConfig(batch_size=2, max_steps=4, eval_interval=2,
                            eval_batches=1, seed=5, warmup_steps=1,
                            gradient_accumulation_steps=2)
    path = tmp_path / "run.pt"
    model = make_model(max_seq_len=8, **MODERN).train()
    train_model(model, train_tokens, validation_tokens,
                TrainingConfig(**(config.to_dict() | {"max_steps": 2})),
                device="cpu", checkpoint_path=path,
                dataset_info={"sha256": "abc"})

    resumed, payload = load_checkpoint(path)
    assert payload["step"] == 2
    assert payload["manifest"]["num_parameters"] == resumed.num_parameters()
    assert payload["manifest"]["dataset"] == {"sha256": "abc"}
    assert "cpu" in payload["rng_state"]

    history = train_model(resumed, train_tokens, validation_tokens, config,
                          device="cpu", resume_state=payload)

    assert [record["step"] for record in history] == [2, 4]
    assert all(math.isfinite(record["validation_loss"]) for record in history)
    assert history[-1]["tokens_per_second"] > 0


def test_resume_with_identical_schedule_is_bitwise_reproducible(tmp_path) -> None:
    train_tokens, validation_tokens = _training_setup()
    config = TrainingConfig(batch_size=2, max_steps=4, eval_interval=2,
                            eval_batches=1, seed=5, lr_schedule="constant")

    straight = make_model(max_seq_len=8).train()
    train_model(straight, train_tokens, validation_tokens, config, device="cpu")

    path = tmp_path / "run.pt"
    partial = make_model(max_seq_len=8).train()
    train_model(partial, train_tokens, validation_tokens,
                TrainingConfig(**(config.to_dict() | {"max_steps": 2})),
                device="cpu", checkpoint_path=path)
    resumed, payload = load_checkpoint(path)
    train_model(resumed, train_tokens, validation_tokens, config,
                device="cpu", resume_state=payload)

    for expected, actual in zip(straight.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_bm25_prefers_rare_specific_terms() -> None:
    documents = [
        tokenize("the model model model is a model"),
        tokenize("rotary position embeddings rotate query and key vectors"),
        tokenize("a model uses rotary embeddings"),
    ]
    ranked = BM25Index(documents).search(tokenize("rotary model"), top_k=3)
    assert ranked[0][0] in {1, 2}
    assert ranked[0][0] == 2  # matches both terms


def test_workspace_search_ranks_best_evidence_across_all_files(tmp_path) -> None:
    # Many weak matches in an early file must not crowd out the best line.
    (tmp_path / "a_noise.md").write_text(
        "\n".join("attention is mentioned here" for _ in range(30)), encoding="utf-8"
    )
    (tmp_path / "z_answer.md").write_text(
        "Grouped query attention shares key value heads across query heads.",
        encoding="utf-8",
    )

    results = search_workspace(tmp_path, "grouped query attention heads", max_results=3)

    assert results[0]["source"] == "z_answer.md"
    assert isinstance(results[0]["score"], float)


def test_sse_stream_emits_tokens_and_done_event(tmp_path) -> None:
    checkpoint = tmp_path / "llm" / "checkpoints" / "tiny.pt"
    save_checkpoint(checkpoint, make_model(max_seq_len=8, **MODERN))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model.json").write_text(
        json.dumps({"provider": "custom_gpt", "checkpoint_path": "llm/checkpoints/tiny.pt"}),
        encoding="utf-8",
    )
    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'api.sqlite3').as_posix()}",
        project_root=tmp_path,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/models/generate/stream",
            json={"provider": "custom_gpt", "prompt": "Hi", "max_new_tokens": 12,
                  "top_p": 0.9, "repetition_penalty": 1.1},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [block for block in response.text.split("\n\n") if block.strip()]
    assert events[0].startswith("event: token")
    assert events[-1].startswith("event: done")
    done = json.loads(events[-1].split("data: ", 1)[1])
    assert done["model"]["provider"] == "custom_gpt"
    assert done["chunks"] >= 1
