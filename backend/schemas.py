"""Validated request and response schemas for the NEXUS API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm.model import GPTConfig
from llm.training.config import TrainingConfig


class APIModel(BaseModel):
    """Base schema that rejects unknown request properties."""

    model_config = ConfigDict(extra="forbid")


class GPTModelSettings(APIModel):
    vocab_size: Literal[256] = 256
    max_seq_len: int = Field(default=128, ge=8, le=512)
    n_layers: int = Field(default=4, ge=1, le=12)
    n_heads: int = Field(default=4, ge=1, le=16)
    d_model: int = Field(default=128, ge=8, le=1024)
    d_ff: int = Field(default=512, ge=8, le=4096)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    norm: Literal["layernorm", "rmsnorm"] = "layernorm"
    mlp: Literal["gelu", "swiglu"] = "gelu"
    position: Literal["learned", "rope"] = "learned"
    tie_embeddings: bool = False
    bias: bool = True

    @model_validator(mode="after")
    def validate_architecture(self) -> GPTModelSettings:
        GPTConfig(**self.model_dump())
        return self

    def to_config(self) -> GPTConfig:
        return GPTConfig(**self.model_dump())


class GPTTrainingSettings(APIModel):
    batch_size: int = Field(default=4, ge=1, le=32)
    max_steps: int = Field(default=200, ge=1, le=5000)
    learning_rate: float = Field(default=0.0003, gt=0.0, le=0.1)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    validation_fraction: float = Field(default=0.1, gt=0.0, lt=1.0)
    eval_interval: int = Field(default=20, ge=1, le=1000)
    eval_batches: int = Field(default=4, ge=1, le=50)
    seed: int = 1337
    lr_schedule: Literal["constant", "cosine"] = "cosine"
    warmup_steps: int = Field(default=0, ge=0, le=1000)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    grad_clip: float | None = Field(default=1.0, gt=0.0, le=100.0)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=64)
    mixed_precision: Literal["auto", "off", "bf16", "fp16"] = "auto"

    @model_validator(mode="after")
    def validate_training(self) -> GPTTrainingSettings:
        TrainingConfig(**self.model_dump())
        return self

    def to_config(self) -> TrainingConfig:
        return TrainingConfig(**self.model_dump())


class GPTTrainingRequest(APIModel):
    model: GPTModelSettings = Field(default_factory=GPTModelSettings)
    training: GPTTrainingSettings = Field(default_factory=GPTTrainingSettings)


class FineTuningRequest(APIModel):
    use_4bit: bool = False
    allow_model_download: bool = False


class AgentTaskRequest(APIModel):
    task: str = Field(min_length=1, max_length=4000)
    approve_write: bool = False
    use_configured_model: bool = False


class ChatMessage(APIModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ModelGenerationRequest(APIModel):
    provider: Literal["custom_gpt", "pretrained", "fine_tuned"] = "custom_gpt"
    prompt: str = Field(min_length=1, max_length=8192)
    messages: list[ChatMessage] = Field(default_factory=list, max_length=16)
    adapter_path: str | None = Field(default=None, max_length=512)
    max_new_tokens: int = Field(default=80, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)

    @model_validator(mode="after")
    def validate_chat_messages(self) -> ModelGenerationRequest:
        if self.messages:
            if self.provider != "pretrained":
                raise ValueError(
                    "Chat messages are supported by the pretrained provider."
                )
            if self.messages[-1].role != "user":
                raise ValueError("The final chat message must be from the user.")
            if self.messages[-1].content != self.prompt:
                raise ValueError("prompt must match the final user chat message.")
        return self


class KnowledgeDocumentCreate(APIModel):
    title: str = Field(min_length=1, max_length=160)
    content: str = Field(min_length=1, max_length=50000)


class KnowledgeDocumentResponse(BaseModel):
    id: str
    title: str
    content: str
    created_at: str


class JobAccepted(BaseModel):
    id: str
    job_type: str
    status: str
    status_url: str


class JobResponse(BaseModel):
    id: str
    job_type: str
    status: str
    request: dict[str, object]
    progress: dict[str, object]
    result: dict[str, object] | None = None
    error: str | None = None
    created_at: str
    updated_at: str
