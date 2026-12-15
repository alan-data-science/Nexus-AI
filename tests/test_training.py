"""Tests for tokenizer, training, checkpoints, evaluation, and generation."""

import pytest
import torch

from llm.checkpoints import load_checkpoint
from llm.evaluation import evaluate_tokens
from llm.inference import generate
from llm.model import GPTConfig, GPTLanguageModel
from llm.tokenizer import ByteTokenizer
from llm.training.config import TrainingConfig
from llm.training.data import split_token_ids
from llm.training.loop import train_model


def small_model() -> GPTLanguageModel:
    return GPTLanguageModel(
        GPTConfig(
            vocab_size=256,
            max_seq_len=8,
            n_layers=1,
            n_heads=2,
            d_model=16,
            d_ff=32,
            dropout=0.0,
        )
    )


def test_byte_tokenizer_round_trips_unicode() -> None:
    tokenizer = ByteTokenizer()
    text = "NEXUS AI — café"

    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.vocab_size == 256


def test_byte_tokenizer_rejects_out_of_range_ids() -> None:
    with pytest.raises(ValueError, match="0 through 255"):
        ByteTokenizer().decode([256])


def test_split_keeps_train_and_validation_disjoint() -> None:
    tokens = torch.arange(100)

    train_tokens, validation_tokens = split_token_ids(tokens, 0.2)

    assert train_tokens.tolist() == list(range(80))
    assert validation_tokens.tolist() == list(range(80, 100))


def test_training_updates_model_and_saves_loadable_checkpoint(tmp_path) -> None:
    torch.manual_seed(1)
    model = small_model()
    before = model.language_model_head.weight.detach().clone()
    tokens = torch.arange(100, dtype=torch.long) % 256
    train_tokens, validation_tokens = tokens[:80], tokens[80:]
    checkpoint_path = tmp_path / "tiny.pt"
    config = TrainingConfig(
        batch_size=2,
        max_steps=2,
        eval_interval=1,
        eval_batches=1,
        seed=3,
    )

    history = train_model(
        model,
        train_tokens,
        validation_tokens,
        config,
        device="cpu",
        checkpoint_path=checkpoint_path,
    )

    assert len(history) == 2
    assert history[-1]["step"] == 2
    assert torch.isfinite(torch.tensor(history[-1]["validation_loss"]))
    assert not torch.equal(before, model.language_model_head.weight)
    loaded_model, metadata = load_checkpoint(checkpoint_path)
    assert metadata["step"] == 2
    assert metadata["tokenizer_name"] == "utf8-byte-v1"
    for actual, expected in zip(model.parameters(), loaded_model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_evaluation_counts_tokens_and_preserves_model_mode() -> None:
    model = small_model().train()
    tokens = torch.arange(19, dtype=torch.long) % 256

    result = evaluate_tokens(model, tokens, torch.device("cpu"))

    assert result.token_count == tokens.numel() - 1
    assert result.loss > 0
    assert result.perplexity > 1
    assert model.training


def test_generation_extends_prompt_and_restores_training_mode() -> None:
    model = small_model().train()
    prompt = torch.tensor([[65, 66]])
    generator = torch.Generator().manual_seed(4)

    output = generate(
        model, prompt, max_new_tokens=3, top_k=5, generator=generator
    )

    assert output.shape == (1, 5)
    assert output[0, :2].tolist() == [65, 66]
    assert model.training


def test_generation_rejects_invalid_temperature() -> None:
    with pytest.raises(ValueError, match="temperature"):
        generate(small_model(), torch.tensor([[65]]), max_new_tokens=1, temperature=0)
