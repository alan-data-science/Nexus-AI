"""Focused tests for the GPT model and its training foundations."""

import json
from types import SimpleNamespace

import pytest
import torch

from fine_tuning.config import FineTuningConfig
from llm.checkpoints import save_checkpoint
from llm.model import GPTConfig, GPTLanguageModel
from llm.model.attention import CausalSelfAttention
from llm.model_interface import (
    ModelConfig,
    ModelInputError,
    PretrainedBackend,
    load_text_model,
)


def small_config(**overrides: int | float) -> GPTConfig:
    settings: dict[str, int | float] = {
        "vocab_size": 31,
        "max_seq_len": 8,
        "n_layers": 2,
        "n_heads": 2,
        "d_model": 16,
        "d_ff": 32,
        "dropout": 0.0,
    }
    settings.update(overrides)
    return GPTConfig(**settings)


def test_model_returns_logits_for_each_input_token() -> None:
    model = GPTLanguageModel(small_config())
    token_ids = torch.randint(0, 31, (3, 5))

    logits = model(token_ids)

    assert logits.shape == (3, 5, 31)


def test_causal_attention_ignores_future_tokens() -> None:
    torch.manual_seed(7)
    attention = CausalSelfAttention(small_config()).eval()
    original = torch.randn(1, 5, 16)
    changed_future = original.clone()
    changed_future[:, 3:, :] += 100

    original_output = attention(original)
    changed_output = attention(changed_future)

    torch.testing.assert_close(original_output[:, :3], changed_output[:, :3])


def test_model_rejects_sequences_longer_than_configured_context() -> None:
    model = GPTLanguageModel(small_config(max_seq_len=4))
    token_ids = torch.randint(0, 31, (1, 5))

    with pytest.raises(ValueError, match="maximum sequence length"):
        model(token_ids)


def test_config_rejects_non_divisible_attention_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible"):
        small_config(d_model=15)


def test_custom_gpt_backend_loads_checkpoint_and_generates_without_download(
    tmp_path,
) -> None:
    config = GPTConfig(
        vocab_size=256,
        max_seq_len=8,
        n_layers=1,
        n_heads=2,
        d_model=16,
        d_ff=32,
        dropout=0.0,
    )
    checkpoint_path = tmp_path / "custom.pt"
    save_checkpoint(checkpoint_path, GPTLanguageModel(config))
    settings_path = tmp_path / "model.json"
    settings_path.write_text(
        '{"provider":"custom_gpt","checkpoint_path":"'
        + str(checkpoint_path).replace("\\", "\\\\")
        + '","max_new_tokens":2,"top_k":4}',
        encoding="utf-8",
    )

    backend = load_text_model(settings_path)

    assert backend.info.provider == "custom_gpt"
    assert backend.info.model_type == "custom"
    assert isinstance(backend.generate("NEXUS"), str)


def test_external_backend_requires_and_uses_explicit_adapter(tmp_path) -> None:
    from llm.model_interface import ExternalBackend

    config = ModelConfig(
        provider="external", model_id="test-provider/model", max_new_tokens=7
    )
    calls: list[tuple[str, int, float, int | None]] = []

    def generate_text(
        prompt: str, max_new_tokens: int, temperature: float, top_k: int | None
    ) -> str:
        calls.append((prompt, max_new_tokens, temperature, top_k))
        return "external result"

    backend = ExternalBackend(config, generate_text)

    assert backend.generate("prompt") == "external result"
    assert backend.info.model_type == "external"
    assert calls == [("prompt", 7, 0.8, 40)]

    settings_path = tmp_path / "external.json"
    settings_path.write_text(
        '{"provider":"external","model_id":"test-provider/model"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="explicitly supplied"):
        load_text_model(settings_path)


def test_pretrained_backend_formats_conversation_and_never_downloads_by_default(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "fine_tuning.json"
    config_path.write_text(
        json.dumps(FineTuningConfig().to_dict()), encoding="utf-8"
    )

    class FakeTokenizer:
        chat_template = "local chat template"
        pad_token_id = 0
        received_messages = None

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, return_tensors
        ):
            self.received_messages = messages
            assert tokenize is True
            assert add_generation_prompt is True
            assert return_tensors == "pt"
            return {
                "input_ids": torch.tensor([[2, 3]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

        def decode(self, token_ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            return "A locally generated answer."

    class FakeModel:
        received_generation = None
        config = SimpleNamespace(max_position_embeddings=64)

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            self.received_generation = kwargs
            return torch.cat((input_ids, torch.tensor([[4, 5]])), dim=1)

    tokenizer = FakeTokenizer()
    model = FakeModel()
    loader_calls = []

    def fake_loader(config, *, allow_download, adapter_path=None):
        loader_calls.append(allow_download)
        return model, tokenizer, torch.device("cpu"), {}

    monkeypatch.setattr("llm.model_interface.load_model_and_tokenizer", fake_loader)
    monkeypatch.setattr(PretrainedBackend, "_cache_key", None)
    monkeypatch.setattr(PretrainedBackend, "_cached_components", None)
    config = ModelConfig(
        provider="pretrained",
        model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        fine_tuning_config_path=str(config_path),
        max_new_tokens=12,
        top_k=8,
    )

    backend = PretrainedBackend(config, config_path)
    second_backend = PretrainedBackend(config, config_path)
    answer = backend.generate_messages(
        [
            {"role": "user", "content": "What is AI?"},
            {"role": "assistant", "content": "AI is a field of computing."},
            {"role": "user", "content": "Give a shorter definition."},
        ]
    )

    assert answer == "A locally generated answer."
    assert second_backend._model is backend._model
    assert backend.info.model_type == "pretrained"
    assert loader_calls == [False]
    assert len(tokenizer.received_messages) == 3
    assert model.received_generation["max_new_tokens"] == 12
    assert model.received_generation["top_k"] == 8

    model.config.max_position_embeddings = 10
    with pytest.raises(ModelInputError, match="exceeds the model context limit"):
        backend.generate_messages(
            [{"role": "user", "content": "This request exceeds the context."}]
        )
