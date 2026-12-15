"""Tests for BPE tokenization, binary token files, and BPE checkpoints."""

import json

import numpy as np
import torch

from llm.checkpoints import load_checkpoint
from llm.inference import generate
from llm.model import GPTConfig, GPTLanguageModel
from llm.model_interface import load_text_model
from llm.tokenizer import END_OF_TEXT, BPETokenizer, load_tokenizer
from llm.training.batches import get_batch
from llm.training.binary_data import encode_to_binary, iter_documents, load_binary_tokens
from llm.training.config import TrainingConfig
from llm.training.loop import train_model

STORIES = [
    "Once upon a time, a little cat found a red ball in the garden.",
    "Tom and Sam went to the park. They played on the swings all day.",
    "The sun was warm. Lily smiled and said, \"Let's share the cake!\" — café",
] * 20


def small_tokenizer() -> BPETokenizer:
    return BPETokenizer.train(STORIES, vocab_size=300)


def write_corpus(path) -> None:
    path.write_text(f"\n{END_OF_TEXT}\n".join(STORIES), encoding="utf-8")


def test_bpe_round_trips_text_and_learns_merges(tmp_path) -> None:
    tokenizer = small_tokenizer()
    text = "Once upon a time, Lily found a café."

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8"))  # merges compress text
    assert tokenizer.decode([*ids, tokenizer.eos_id]) == text
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    loaded = load_tokenizer(tokenizer.name, path)
    assert loaded.encode(text) == ids


def test_stream_decode_matches_full_decode() -> None:
    tokenizer = small_tokenizer()
    ids = tokenizer.encode("They played — café smiles all day.")

    assert "".join(tokenizer.stream_decode(ids)) == tokenizer.decode(ids)


def test_iter_documents_splits_on_end_of_text_across_chunks(tmp_path) -> None:
    corpus = tmp_path / "stories.txt"
    write_corpus(corpus)

    documents = list(iter_documents(corpus, chunk_bytes=37))

    assert documents == [story.strip() for story in STORIES]


def test_binary_encoding_and_memmap_batches(tmp_path) -> None:
    tokenizer = small_tokenizer()
    corpus = tmp_path / "stories.txt"
    write_corpus(corpus)

    count = encode_to_binary(corpus, tmp_path / "train.bin", tokenizer, batch_documents=7)
    tokens = load_binary_tokens(tmp_path / "train.bin")

    assert count == tokens.shape[0]
    assert int((np.asarray(tokens) == tokenizer.eos_id).sum()) == len(STORIES)
    first_story = tokens[: int(np.argmax(np.asarray(tokens) == tokenizer.eos_id))]
    assert tokenizer.decode(first_story.tolist()) == STORIES[0]

    inputs, targets = get_batch(tokens, 4, 16, torch.device("cpu"))
    assert inputs.dtype == torch.int64 and inputs.shape == (4, 16)
    torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])


def test_memmap_training_saves_bpe_checkpoint_usable_by_backend(tmp_path) -> None:
    tokenizer = small_tokenizer()
    tokenizer_path = tmp_path / "tok.json"
    tokenizer.save(tokenizer_path)
    corpus = tmp_path / "stories.txt"
    write_corpus(corpus)
    encode_to_binary(corpus, tmp_path / "all.bin", tokenizer)
    tokens = load_binary_tokens(tmp_path / "all.bin")
    split = int(tokens.shape[0] * 0.8)

    torch.manual_seed(0)
    model = GPTLanguageModel(GPTConfig(vocab_size=tokenizer.vocab_size, max_seq_len=16,
                                       n_layers=1, n_heads=2, d_model=16, d_ff=32,
                                       dropout=0.0, position="rope", norm="rmsnorm",
                                       mlp="swiglu", tie_embeddings=True, bias=False))
    checkpoint = tmp_path / "bpe.pt"
    history = train_model(
        model, tokens[:split], tokens[split:],
        TrainingConfig(batch_size=2, max_steps=2, eval_interval=1, eval_batches=1),
        device="cpu", checkpoint_path=checkpoint, tokenizer_name=tokenizer.name,
        checkpoint_extra={"tokenizer_path": str(tokenizer_path)},
    )
    assert history[-1]["step"] == 2

    _, payload = load_checkpoint(checkpoint)
    assert payload["tokenizer_name"] == tokenizer.name
    settings = tmp_path / "model.json"
    settings.write_text(json.dumps({"provider": "custom_gpt",
                                    "checkpoint_path": str(checkpoint),
                                    "max_new_tokens": 8}), encoding="utf-8")
    backend = load_text_model(settings)
    assert isinstance(backend.generate("Once upon"), str)
    assert isinstance("".join(backend.stream("Once upon")), str)


def test_generation_stops_at_stop_token() -> None:
    torch.manual_seed(0)
    model = GPTLanguageModel(GPTConfig(vocab_size=8, max_seq_len=16, n_layers=1,
                                       n_heads=1, d_model=8, d_ff=16, dropout=0.0))
    with torch.no_grad():
        model.language_model_head.bias.fill_(-100.0)
        model.language_model_head.bias[3] = 100.0  # always predicts token 3

    output = generate(model, torch.tensor([[1]]), max_new_tokens=5, stop_token_id=3)

    assert output.tolist() == [[1]]


def test_model_card_describes_architecture_size_and_training(tmp_path) -> None:
    from llm.checkpoints import save_checkpoint
    from llm.model_card import describe_checkpoint

    model = GPTLanguageModel(GPTConfig(vocab_size=64, max_seq_len=16, n_layers=1, n_heads=2,
                                       d_model=16, d_ff=32, position="rope", norm="rmsnorm",
                                       mlp="swiglu", tie_embeddings=True, bias=False))
    path = tmp_path / "card.pt"
    save_checkpoint(path, model, step=42, history=[{"step": 42, "validation_loss": 1.0}],
                    tokenizer_name="bpe-64")

    card = describe_checkpoint(path)

    assert card["architecture"].startswith("LLaMA-style (RoPE, RMSNorm, SwiGLU)")
    assert card["parameters"] == model.num_parameters()  # tied weights counted once
    assert card["training_steps"] == 42
    assert card["validation_perplexity"] == 2.72
    assert card["tokenizer"] == "bpe-64"
