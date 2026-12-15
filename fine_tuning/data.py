"""Instruction dataset formatting and response-only loss masking."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _token_ids(encoded: Any) -> list[int]:
    """Normalize tokenizer output to a flat list of token IDs.

    transformers 5 returns a BatchEncoding (a mapping with ``input_ids``) from
    ``apply_chat_template(tokenize=True)``, where 4.x returned a plain list.
    Iterating the mapping directly would yield its keys, not token IDs.
    """
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    encoded = list(encoded)
    if encoded and isinstance(encoded[0], list | tuple):
        encoded = list(encoded[0])
    if not all(isinstance(token, int) for token in encoded):
        raise TypeError("Tokenizer did not return integer token IDs.")
    return encoded


def _encode_chat_example(
    example: Mapping[str, Any], tokenizer: Any, max_seq_len: int
) -> dict[str, list[int]]:
    instruction = example.get("instruction")
    response = example.get("response")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Each example needs a non-empty instruction string.")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Each example needs a non-empty response string.")

    messages = [{"role": "user", "content": instruction}]
    if getattr(tokenizer, "chat_template", None):
        prefix_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        input_ids = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": response}],
            tokenize=True,
            add_generation_prompt=False,
        )
    else:
        prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
        full_text = prompt + response.strip()
        if getattr(tokenizer, "eos_token", None):
            full_text += tokenizer.eos_token
        prefix_ids = tokenizer.encode(prompt, add_special_tokens=True)
        input_ids = tokenizer.encode(full_text, add_special_tokens=True)

    prefix_ids = _token_ids(prefix_ids)
    input_ids = _token_ids(input_ids)[:max_seq_len]
    prompt_length = min(len(prefix_ids), len(input_ids))
    labels = [-100] * prompt_length + input_ids[prompt_length:]
    if not any(label != -100 for label in labels):
        raise ValueError(
            "The example has no response tokens after truncation; increase max_seq_len."
        )
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def encode_chat_example(
    example: Mapping[str, Any], tokenizer: Any, max_seq_len: int
) -> dict[str, list[int]]:
    """Encode an instruction/response pair and mask prompt tokens from the loss."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be greater than zero.")
    return _encode_chat_example(example, tokenizer, max_seq_len)
