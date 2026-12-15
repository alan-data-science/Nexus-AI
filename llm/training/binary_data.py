"""Tokenize large text corpora into memory-mapped binary token files.

Corpora far larger than RAM are encoded once into a flat ``uint16`` array on
disk (the nanoGPT / llama2.c approach). Training then samples random windows
through ``numpy.memmap`` so only the bytes actually used are paged in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from llm.tokenizer.bpe_tokenizer import END_OF_TEXT, BPETokenizer

TOKEN_DTYPE = np.uint16


def iter_documents(
    path: str | Path, separator: str = END_OF_TEXT, chunk_bytes: int = 8 << 20
) -> Iterator[str]:
    """Stream documents separated by ``separator`` without loading the file."""
    buffer = ""
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        while chunk := handle.read(chunk_bytes):
            buffer += chunk
            *documents, buffer = buffer.split(separator)
            for document in documents:
                if document.strip():
                    yield document.strip()
    if buffer.strip():
        yield buffer.strip()


def encode_to_binary(
    source: str | Path,
    destination: str | Path,
    tokenizer: BPETokenizer,
    batch_documents: int = 4096,
    max_documents: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Encode documents (each followed by end-of-text) into a uint16 file."""
    if tokenizer.vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
        raise ValueError("Vocabulary is too large for uint16 token storage.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    total_tokens = 0
    total_documents = 0
    batch: list[str] = []

    def flush(handle) -> None:
        nonlocal total_tokens
        encoded = tokenizer.encode_batch(batch)
        flat = np.concatenate(
            [np.asarray([*ids, tokenizer.eos_id], dtype=TOKEN_DTYPE) for ids in encoded]
        )
        flat.tofile(handle)
        total_tokens += flat.size
        batch.clear()

    with temporary.open("wb") as handle:
        for document in iter_documents(source):
            batch.append(document)
            total_documents += 1
            if len(batch) >= batch_documents:
                flush(handle)
                if progress is not None:
                    progress(total_documents, total_tokens)
            if max_documents is not None and total_documents >= max_documents:
                break
        if batch:
            flush(handle)
    temporary.replace(destination)
    if progress is not None:
        progress(total_documents, total_tokens)
    return total_tokens


def load_binary_tokens(path: str | Path) -> np.memmap:
    """Open a token file read-only without reading it into memory."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Token file does not exist: {path}")
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
