"""No-download tests for fine-tuning configuration and prompt masking."""

import importlib.util
import json

import pytest
import torch

from fine_tuning.config import FineTuningConfig
from fine_tuning.data import encode_chat_example
from fine_tuning.training.pipeline import (
    collate_instruction_batch,
    load_instruction_splits,
)


class CharacterTokenizer:
    """Small deterministic tokenizer fake used only for formatting tests."""

    chat_template = None
    eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        values = [ord(character) for character in text]
        return ([1] + values) if add_special_tokens else values


def test_finetuning_config_loads_json_and_target_modules(tmp_path) -> None:
    path = tmp_path / "fine_tuning.json"
    path.write_text(
        json.dumps({"target_modules": ["q_proj"], "max_steps": 3}),
        encoding="utf-8",
    )

    config = FineTuningConfig.from_json(path)

    assert config.target_modules == ("q_proj",)
    assert config.max_steps == 3


def test_instruction_tokens_are_masked_from_loss() -> None:
    example = {"instruction": "Say hello", "response": "Hello."}

    encoded = encode_chat_example(example, CharacterTokenizer(), max_seq_len=128)

    response_start = len(
        CharacterTokenizer().encode("### Instruction:\nSay hello\n\n### Response:\n")
    )
    assert encoded["labels"][:response_start] == [-100] * response_start
    assert any(label != -100 for label in encoded["labels"])
    assert len(encoded["input_ids"]) == len(encoded["labels"])


class ChatTemplateTokenizer:
    """Mimics transformers 5: apply_chat_template returns a mapping."""

    chat_template = "fake"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return {"input_ids": [ord(c) for c in text], "attention_mask": [1] * len(text)}


def test_chat_template_mapping_output_is_encoded_as_token_ids() -> None:
    encoded = encode_chat_example(
        {"instruction": "Hi", "response": "Hello there."}, ChatTemplateTokenizer(), 256
    )

    prompt_length = len("<user>Hi<assistant>")
    assert all(isinstance(token, int) for token in encoded["input_ids"])
    assert encoded["labels"][:prompt_length] == [-100] * prompt_length
    response = [chr(t) for t in encoded["labels"] if t != -100]
    assert "".join(response) == "Hello there."


def test_instruction_rejects_response_truncated_by_context() -> None:
    with pytest.raises(ValueError, match="no response tokens"):
        encode_chat_example(
            {"instruction": "long prompt", "response": "answer"},
            CharacterTokenizer(),
            max_seq_len=5,
        )


def test_local_jsonl_loads_into_hugging_face_train_and_validation_splits() -> None:
    config = FineTuningConfig()

    train_data, validation_data = load_instruction_splits(
        config.dataset_path, CharacterTokenizer(), config
    )

    assert len(train_data) + len(validation_data) == 10
    assert len(validation_data) == 2
    assert any(value != -100 for value in validation_data[0]["labels"])


def test_batch_collator_does_not_mask_real_eos_id_tokens() -> None:
    batch = collate_instruction_batch(
        [
            {"input_ids": [1, 2], "labels": [-100, 2]},
            {"input_ids": [3], "labels": [3]},
        ],
        pad_token_id=2,
    )

    assert batch["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert batch["labels"].tolist() == [[-100, 2], [3, -100]]


def test_finetuning_config_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        FineTuningConfig(batch_size=0)


def test_local_random_model_can_train_and_save_a_lora_adapter(
    tmp_path, monkeypatch
) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from fine_tuning.training.pipeline import run_finetuning

    vocab = {
        "[UNK]": 0,
        "[PAD]": 1,
        "[BOS]": 2,
        "[EOS]": 3,
        "###": 4,
        "Instruction": 5,
        "Response": 6,
        "Say": 7,
        "hello": 8,
        "world": 9,
        "How": 10,
        "learn": 11,
        "A": 12,
        "model": 13,
        "uses": 14,
        "tokens": 15,
        "Why": 16,
        "train": 17,
        "small": 18,
        "text": 19,
        "Hello": 20,
        "Hi": 21,
        "It": 22,
        "words": 23,
        "To": 24,
        "practice": 25,
    }
    backend_tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend_tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    local_model = tmp_path / "local-base"
    local_model.mkdir()
    tokenizer.save_pretrained(local_model)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=32,
            n_ctx=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
            n_inner=32,
            bos_token_id=vocab["[BOS]"],
            eos_token_id=vocab["[EOS]"],
            pad_token_id=vocab["[PAD]"],
        )
    ).save_pretrained(local_model)

    dataset_path = tmp_path / "instructions.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps({"instruction": "Say hello", "response": "Hello world"}),
                json.dumps({"instruction": "How learn", "response": "A model uses tokens"}),
                json.dumps({"instruction": "Why train", "response": "To practice"}),
                json.dumps({"instruction": "Say world", "response": "Hi"}),
            ]
        ),
        encoding="utf-8",
    )
    config = FineTuningConfig(
        model_name_or_path=str(local_model),
        dataset_path=str(dataset_path),
        output_dir=str(tmp_path / "adapter"),
        max_seq_len=32,
        batch_size=1,
        gradient_accumulation_steps=1,
        epochs=1,
        max_steps=1,
        eval_steps=1,
        logging_steps=1,
        target_modules=("c_attn",),
        validation_fraction=0.25,
        min_free_ram_mb=128,
        min_free_vram_mb=128,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = run_finetuning(config)

    assert result["steps"] == 1
    assert result["trainable_parameters"] > 0
    assert (tmp_path / "adapter" / "adapter_config.json").is_file()
    assert (tmp_path / "adapter" / "training_results.json").is_file()

    from fine_tuning.evaluation.metrics import evaluate_adapter
    from fine_tuning.model_loading import load_model_and_tokenizer

    evaluation = evaluate_adapter(config, str(tmp_path / "adapter"))
    assert evaluation["validation_loss"] > 0
    loaded_model, loaded_tokenizer, device, _ = load_model_and_tokenizer(
        config, adapter_path=str(tmp_path / "adapter")
    )
    prompt = loaded_tokenizer("Say hello", return_tensors="pt").input_ids.to(device)
    completion = loaded_model.generate(
        prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=2,
        do_sample=False,
        pad_token_id=loaded_tokenizer.pad_token_id,
    )
    assert prompt.shape[1] < completion.shape[1] <= prompt.shape[1] + 2


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="QLoRA integration requires CUDA."
)
def test_local_random_model_can_train_a_4bit_adapter(tmp_path) -> None:
    if importlib.util.find_spec("bitsandbytes") is None:
        pytest.skip("Optional bitsandbytes dependency is not installed.")

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from fine_tuning.training.pipeline import run_finetuning

    vocab = {
        "[UNK]": 0,
        "[PAD]": 1,
        "[BOS]": 2,
        "[EOS]": 3,
        "Instruction": 4,
        "Response": 5,
        "Say": 6,
        "hello": 7,
        "world": 8,
        "Why": 9,
        "train": 10,
        "small": 11,
        "A": 12,
        "model": 13,
        "learns": 14,
        "text": 15,
        "To": 16,
        "practice": 17,
        "Hi": 18,
    }
    backend_tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend_tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    local_model = tmp_path / "local-llama"
    local_model.mkdir()
    tokenizer.save_pretrained(local_model)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            bos_token_id=vocab["[BOS]"],
            eos_token_id=vocab["[EOS]"],
            pad_token_id=vocab["[PAD]"],
        )
    ).save_pretrained(local_model)
    dataset_path = tmp_path / "instructions.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps({"instruction": "Say hello", "response": "Hello world"}),
                json.dumps({"instruction": "Why train", "response": "To practice"}),
                json.dumps({"instruction": "Say world", "response": "Hi"}),
                json.dumps({"instruction": "Why small", "response": "A model learns"}),
            ]
        ),
        encoding="utf-8",
    )
    config = FineTuningConfig(
        model_name_or_path=str(local_model),
        dataset_path=str(dataset_path),
        output_dir=str(tmp_path / "qlora-adapter"),
        max_seq_len=32,
        batch_size=1,
        gradient_accumulation_steps=1,
        epochs=1,
        max_steps=1,
        eval_steps=1,
        logging_steps=1,
        target_modules=("q_proj", "v_proj"),
        use_4bit=True,
        validation_fraction=0.25,
        min_free_ram_mb=128,
        min_free_vram_mb=128,
    )

    result = run_finetuning(config)

    assert result["steps"] == 1
    assert result["trainable_parameters"] > 0
    assert (tmp_path / "qlora-adapter" / "adapter_config.json").is_file()
