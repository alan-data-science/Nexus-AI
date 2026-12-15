"""Common, explicitly identified text-generation backends for NEXUS agents."""

from __future__ import annotations

import codecs
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar, Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field

from fine_tuning.config import FineTuningConfig
from fine_tuning.model_loading import load_model_and_tokenizer
from llm.checkpoints import load_checkpoint
from llm.inference.generation import generate, stream_generate
from llm.tokenizer import BPETokenizer, load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ModelInputError(ValueError):
    """Raised when a valid API request exceeds a model's supported input shape."""


class ModelConfig(BaseModel):
    """Configuration for selecting a scratch, fine-tuned, or external model."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["custom_gpt", "pretrained", "fine_tuned", "external"]
    checkpoint_path: str | None = None
    fine_tuning_config_path: str | None = None
    adapter_path: str | None = None
    model_id: str | None = None
    max_new_tokens: int = Field(default=80, ge=1, le=2048)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        """Load a validated model selection from a JSON file."""
        import json

        with Path(path).open(encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("The model configuration must be a JSON object.")
        return cls.model_validate(values)


class ModelInfo(BaseModel):
    """Public identity information that distinguishes model types."""

    provider: str
    model_type: Literal["custom", "pretrained", "fine_tuned", "external"]
    model_id: str


class TextGenerationModel(Protocol):
    """Minimal interface consumed by agent nodes."""

    @property
    def info(self) -> ModelInfo: ...

    def generate(self, prompt: str) -> str: ...


class CustomGPTBackend:
    """Generate text using a saved NEXUS GPT checkpoint and byte tokenizer."""

    def __init__(self, config: ModelConfig, checkpoint_path: str | Path) -> None:
        self._config = config
        self._checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model, metadata = load_checkpoint(self._checkpoint_path, self._device)
        self._tokenizer = load_tokenizer(
            str(metadata.get("tokenizer_name", "")),
            metadata.get("tokenizer_path"),
            project_root=PROJECT_ROOT,
        )
        if self._model.config.vocab_size != self._tokenizer.vocab_size:
            raise ValueError(
                "The NEXUS checkpoint vocabulary does not match its tokenizer."
            )
        self._model.eval()
        self._info = ModelInfo(
            provider="custom_gpt",
            model_type="custom",
            model_id=str(self._checkpoint_path),
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def _sampling(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self._config.max_new_tokens,
            "temperature": self._config.temperature,
            "top_k": min(self._config.top_k, self._model.config.vocab_size)
            if self._config.top_k is not None
            else None,
            "top_p": self._config.top_p,
            "repetition_penalty": self._config.repetition_penalty,
            "stop_token_id": getattr(self._tokenizer, "eos_id", None),
        }

    def _encode(self, prompt: str) -> torch.Tensor:
        if not prompt.strip():
            raise ValueError("The model prompt must not be empty.")
        return torch.tensor(
            [self._tokenizer.encode(prompt)], dtype=torch.long, device=self._device
        )

    def generate(self, prompt: str) -> str:
        token_ids = self._encode(prompt)
        generated = generate(self._model, token_ids, **self._sampling())
        return self._tokenizer.decode(generated[0, token_ids.size(1) :].tolist())

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield decoded text as soon as complete UTF-8 characters are sampled."""
        token_ids = self._encode(prompt)
        tokens = stream_generate(self._model, token_ids, **self._sampling())
        if isinstance(self._tokenizer, BPETokenizer):
            yield from self._tokenizer.stream_decode(int(token[0, 0]) for token in tokens)
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token in tokens:
            text = decoder.decode(bytes([int(token[0, 0])]))
            if text:
                yield text
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail


class HuggingFaceChatMixin:
    """Chat formatting, generation, and streaming shared by Hugging Face backends.

    The pretrained model and LoRA-adapted models must format prompts exactly
    as the fine-tuning pipeline does (the tokenizer's chat template);
    otherwise an adapter is queried in a format it was never trained on.
    Subclasses provide ``_model``, ``_tokenizer``, ``_device``, and ``_config``.
    """

    _generation_lock: ClassVar[Lock] = Lock()

    @torch.no_grad()
    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("The model prompt must not be empty.")
        return self.generate_messages([{"role": "user", "content": prompt}])

    @torch.no_grad()
    def generate_messages(
        self, messages: Sequence[Mapping[str, str]]
    ) -> str:
        input_ids, attention_mask = self._prepare_messages(messages)
        with self._generation_lock:
            generated = self._model.generate(
                input_ids,
                attention_mask=attention_mask,
                **self._generation_kwargs(),
            )
        text = self._tokenizer.decode(
            generated[0, input_ids.size(1) :], skip_special_tokens=True
        ).strip()
        if not text:
            raise RuntimeError("The model returned an empty response.")
        return text

    def stream_messages(
        self, messages: Sequence[Mapping[str, str]]
    ) -> Iterator[str]:
        """Yield response text incrementally using a background generate() call."""
        from threading import Thread

        from transformers import TextIteratorStreamer

        input_ids, attention_mask = self._prepare_messages(messages)
        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300
        )
        errors: list[BaseException] = []

        def run() -> None:
            try:
                with self._generation_lock, torch.no_grad():
                    self._model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        streamer=streamer,
                        **self._generation_kwargs(),
                    )
            except BaseException as exc:  # surfaced to the consumer below
                errors.append(exc)
                streamer.end()

        worker = Thread(target=run, daemon=True)
        worker.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        worker.join()
        if errors:
            raise RuntimeError(str(errors[0])) from errors[0]

    def _generation_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self._config.max_new_tokens,
            "do_sample": True,
            "temperature": self._config.temperature,
            "top_k": self._config.top_k or 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if self._config.top_p is not None:
            kwargs["top_p"] = self._config.top_p
        if self._config.repetition_penalty != 1.0:
            kwargs["repetition_penalty"] = self._config.repetition_penalty
        return kwargs

    def _prepare_messages(
        self, messages: Sequence[Mapping[str, str]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not messages:
            raise ModelInputError("At least one chat message is required.")
        if any(
            message.get("role") not in {"user", "assistant"}
            or not message.get("content", "").strip()
            for message in messages
        ):
            raise ModelInputError(
                "Chat messages require a user/assistant role and content."
            )
        if messages[-1].get("role") != "user":
            raise ModelInputError("The final chat message must be from the user.")

        chat_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        if getattr(self._tokenizer, "chat_template", None):
            chat_input = self._tokenizer.apply_chat_template(
                chat_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(chat_input, Mapping):
                input_ids = chat_input["input_ids"]
                attention_mask = chat_input.get("attention_mask")
            else:
                input_ids = chat_input
                attention_mask = None
            input_ids = input_ids.to(self._device)
            attention_mask = (
                attention_mask.to(self._device)
                if attention_mask is not None
                else torch.ones_like(input_ids)
            )
        else:
            prompt = "\n".join(
                f"{message['role'].title()}: {message['content']}"
                for message in chat_messages
            )
            encoded = self._tokenizer(
                f"{prompt}\nAssistant:", return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(self._device)
            attention_mask = encoded["attention_mask"].to(self._device)

        model_config = getattr(self._model, "config", None)
        context_limit = getattr(
            model_config,
            "max_position_embeddings",
            getattr(model_config, "n_positions", None),
        )
        if (
            isinstance(context_limit, int)
            and input_ids.size(1) + self._config.max_new_tokens > context_limit
        ):
            raise ModelInputError(
                f"Conversation plus requested output exceeds the model context "
                f"limit of {context_limit} tokens. Shorten the conversation or "
                "request fewer output tokens."
            )
        return input_ids, attention_mask


class PretrainedBackend(HuggingFaceChatMixin):
    """Run local Hugging Face causal-LM inference with its instruction template."""

    _load_lock: ClassVar[Lock] = Lock()
    _cache_key: ClassVar[tuple[str, bool, bool] | None] = None
    _cached_components: ClassVar[
        tuple[torch.nn.Module, Any, torch.device, dict[str, int]] | None
    ] = None

    def __init__(
        self,
        config: ModelConfig,
        fine_tuning_config_path: str | Path,
        *,
        allow_download: bool = False,
    ) -> None:
        if config.provider != "pretrained":
            raise ValueError("PretrainedBackend requires the pretrained provider.")
        self._config = config
        self._fine_tuning_config = FineTuningConfig.from_json(
            fine_tuning_config_path
        )
        if (
            config.model_id
            and config.model_id != self._fine_tuning_config.model_name_or_path
        ):
            raise ValueError(
                "The configured pretrained model_id must match "
                "fine_tuning.model_name_or_path."
            )
        cache_key = (
            self._fine_tuning_config.model_name_or_path,
            self._fine_tuning_config.use_4bit,
            torch.cuda.is_available(),
        )
        backend_type = type(self)
        with backend_type._load_lock:
            if (
                backend_type._cache_key != cache_key
                or backend_type._cached_components is None
            ):
                backend_type._cached_components = load_model_and_tokenizer(
                    self._fine_tuning_config,
                    allow_download=allow_download,
                )
                backend_type._cache_key = cache_key
            (
                self._model,
                self._tokenizer,
                self._device,
                _,
            ) = backend_type._cached_components
        self._model.eval()
        self._info = ModelInfo(
            provider="pretrained",
            model_type="pretrained",
            model_id=self._fine_tuning_config.model_name_or_path,
        )

    @property
    def info(self) -> ModelInfo:
        return self._info


class FineTunedBackend(HuggingFaceChatMixin):
    """Generate text with a local Hugging Face base model and PEFT adapter."""

    def __init__(
        self,
        config: ModelConfig,
        fine_tuning_config_path: str | Path,
        adapter_path: str | Path,
        *,
        allow_download: bool = False,
    ) -> None:
        self._config = config
        self._fine_tuning_config = FineTuningConfig.from_json(
            fine_tuning_config_path
        )
        resolved_adapter = str(Path(adapter_path).expanduser().resolve())
        self._model, self._tokenizer, self._device, _ = load_model_and_tokenizer(
            self._fine_tuning_config,
            allow_download=allow_download,
            adapter_path=resolved_adapter,
        )
        self._model.eval()
        self._info = ModelInfo(
            provider="fine_tuned",
            model_type="fine_tuned",
            model_id=(
                f"{self._fine_tuning_config.model_name_or_path} "
                f"with adapter {resolved_adapter}"
            ),
        )

    @property
    def info(self) -> ModelInfo:
        return self._info


class ExternalBackend:
    """Adapt an explicitly supplied external generation callable."""

    def __init__(
        self,
        config: ModelConfig,
        generator: Callable[[str, int, float, int | None], str],
    ) -> None:
        if not config.model_id:
            raise ValueError("External models require an explicit model_id.")
        self._config = config
        self._generator = generator
        self._info = ModelInfo(
            provider="external", model_type="external", model_id=config.model_id
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("The model prompt must not be empty.")
        result = self._generator(
            prompt,
            self._config.max_new_tokens,
            self._config.temperature,
            self._config.top_k,
        )
        if not isinstance(result, str):
            raise TypeError("The external model adapter must return text.")
        return result


def load_text_model(
    config_path: str | Path,
    *,
    allow_download: bool = False,
    external_generator: Callable[[str, int, float, int | None], str] | None = None,
    project_root: str | Path | None = None,
) -> TextGenerationModel:
    """Load the selected backend; uncached model downloads remain opt-in."""
    config = ModelConfig.from_json(config_path)
    if project_root is None:
        config_directory = Path(config_path).expanduser().resolve().parent
        root = (
            config_directory.parent
            if config_directory.name.lower() == "configs"
            else config_directory
        )
    else:
        root = Path(project_root).expanduser().resolve()
    if config.provider == "custom_gpt":
        if not config.checkpoint_path:
            raise ValueError("custom_gpt requires checkpoint_path.")
        checkpoint = Path(config.checkpoint_path).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = root / checkpoint
        return CustomGPTBackend(config, checkpoint)
    if config.provider == "fine_tuned":
        if not config.fine_tuning_config_path or not config.adapter_path:
            raise ValueError(
                "fine_tuned requires fine_tuning_config_path and adapter_path."
            )
        fine_tuning_config = Path(config.fine_tuning_config_path).expanduser()
        adapter_path = Path(config.adapter_path).expanduser()
        if not fine_tuning_config.is_absolute():
            fine_tuning_config = root / fine_tuning_config
        if not adapter_path.is_absolute():
            adapter_path = root / adapter_path
        return FineTunedBackend(
            config,
            fine_tuning_config,
            adapter_path,
            allow_download=allow_download,
        )
    if config.provider == "pretrained":
        if not config.fine_tuning_config_path:
            raise ValueError("pretrained requires fine_tuning_config_path.")
        fine_tuning_config = Path(config.fine_tuning_config_path).expanduser()
        if not fine_tuning_config.is_absolute():
            fine_tuning_config = root / fine_tuning_config
        return PretrainedBackend(
            config,
            fine_tuning_config,
            allow_download=allow_download,
        )
    if external_generator is None:
        raise ValueError(
            "The external provider requires an explicitly supplied generator adapter."
        )
    return ExternalBackend(config, external_generator)
