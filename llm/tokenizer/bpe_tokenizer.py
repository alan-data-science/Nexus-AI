"""Byte-level BPE tokenizer trained on local text (GPT-2 style).

Byte-level BPE starts from the 256 byte values, so any UTF-8 text can be
encoded, then learns merges of frequent byte sequences into subword tokens.
Training and encoding use the Rust ``tokenizers`` library for speed.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

END_OF_TEXT = "<|endoftext|>"


class BPETokenizer:
    """Subword tokenizer with a single end-of-text special token."""

    def __init__(self, tokenizer: Tokenizer, path: str | Path | None = None) -> None:
        self._tokenizer = tokenizer
        self.path = Path(path) if path is not None else None
        eos = tokenizer.token_to_id(END_OF_TEXT)
        if eos is None:
            raise ValueError(f"Tokenizer is missing the {END_OF_TEXT} special token.")
        self.eos_id = eos

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def name(self) -> str:
        return f"bpe-{self.vocab_size}"

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 4096) -> BPETokenizer:
        """Learn merges from an iterator of text samples."""
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=[END_OF_TEXT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file does not exist: {path}")
        return cls(Tokenizer.from_file(str(path)), path)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(path))
        self.path = path

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        return self._tokenizer.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [encoding.ids for encoding in self._tokenizer.encode_batch(texts)]

    def decode(self, token_ids: Iterable[int]) -> str:
        values = list(token_ids)
        if any(not 0 <= value < self.vocab_size for value in values):
            raise ValueError("Token ID is outside the tokenizer vocabulary.")
        return self._tokenizer.decode(values, skip_special_tokens=True)

    def stream_decode(self, token_ids: Iterable[int]) -> Iterator[str]:
        """Yield text increments as tokens arrive (merges can span tokens)."""
        seen: list[int] = []
        emitted = ""
        for token_id in token_ids:
            seen.append(int(token_id))
            text = self.decode(seen)
            # Hold back output that ends inside an incomplete UTF-8 character.
            if text.endswith("�"):
                continue
            if text.startswith(emitted) and len(text) > len(emitted):
                yield text[len(emitted) :]
                emitted = text
        final = self.decode(seen)
        if final.startswith(emitted) and len(final) > len(emitted):
            yield final[len(emitted) :]
