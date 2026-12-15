"""A dependency-free UTF-8 byte tokenizer for small educational experiments."""

from __future__ import annotations

from collections.abc import Iterable


class ByteTokenizer:
    """Map UTF-8 bytes directly to token IDs in the range 0 through 255."""

    vocab_size = 256
    name = "utf8-byte-v1"

    def encode(self, text: str) -> list[int]:
        """Encode text as UTF-8 byte IDs."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode byte IDs, replacing malformed partial UTF-8 sequences."""
        values = list(token_ids)
        if any(
            not isinstance(value, int) or value < 0 or value >= self.vocab_size
            for value in values
        ):
            raise ValueError("Every token ID must be an integer from 0 through 255.")
        return bytes(values).decode("utf-8", errors="replace")
