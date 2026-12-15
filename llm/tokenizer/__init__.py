"""Tokenizers used by NEXUS-LLM."""

from __future__ import annotations

from pathlib import Path

from llm.tokenizer.bpe_tokenizer import END_OF_TEXT, BPETokenizer
from llm.tokenizer.byte_tokenizer import ByteTokenizer

__all__ = ["END_OF_TEXT", "BPETokenizer", "ByteTokenizer", "load_tokenizer"]


def load_tokenizer(
    name: str, path: str | Path | None = None, project_root: str | Path | None = None
) -> ByteTokenizer | BPETokenizer:
    """Return the tokenizer a checkpoint was trained with."""
    if name == ByteTokenizer.name:
        return ByteTokenizer()
    if name.startswith("bpe-"):
        if not path:
            raise ValueError("BPE checkpoints must record their tokenizer_path.")
        resolved = Path(path)
        if not resolved.is_absolute() and project_root is not None:
            resolved = Path(project_root) / resolved
        tokenizer = BPETokenizer.load(resolved)
        if tokenizer.name != name:
            raise ValueError(f"Tokenizer file is {tokenizer.name}, checkpoint expects {name}.")
        return tokenizer
    raise ValueError(f"Unsupported tokenizer: {name}")
