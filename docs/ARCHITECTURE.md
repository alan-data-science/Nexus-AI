# NEXUS AI architecture

NEXUS AI is a local-first learning platform with two model paths, an agent
workflow, a FastAPI service, SQL persistence, and a React operations dashboard.
The educational GPT and Hugging Face fine-tuning pipeline are independent
model implementations; neither is represented as a commercial model.

## Components

```text
React/Vite dashboard
        │ HTTP /api (local Vite proxy)
        ▼
FastAPI routes ─────── SQLAlchemy ─────── SQLite (default) / PostgreSQL URL
        │
        ├── background job queue ── scratch GPT training
        │                        ├─ LoRA/QLoRA fine-tuning
        │                        └─ LangGraph agent execution
        ├── model inference
        ├── approved local workspace tools
        └── local text knowledge documents
```

### Scratch GPT (`llm/`)

- `model/` defines the decoder-only Transformer and causal attention.
- `tokenizer/` implements a UTF-8 byte tokenizer.
- `training/` loads the small local corpus, splits tokens, trains with AdamW,
  reports evaluation loss, and saves checkpoints.
- `checkpoints.py` persists model configuration and weights.
- `inference/` performs autoregressive sampling.

The starter model is intentionally small. Its generated output is not reliable
general-purpose language and must not be presented as a commercial-quality
assistant.

### Fine-tuning (`fine_tuning/`)

The separate Hugging Face pipeline loads a causal base model and local
instruction data, trains a PEFT LoRA adapter, evaluates it, and saves the
adapter separately. QLoRA is optional and requires compatible CUDA and
bitsandbytes. Model downloads are disabled unless a caller explicitly consents.

### Agents (`agents/`, `tools/`)

The LangGraph flow is planner → local researcher → analyst → documenter →
quality reviewer. Structured results and execution events are returned and
stored. The researcher reads approved text-like files under the selected
workspace; the tools do not expose shell execution or unrestricted filesystem
access. File writes are held until `approval_granted` is explicit and are
restricted to `docs/generated/`.

The shared model interface supports the scratch checkpoint, local Hugging Face
adapters, and caller-supplied external adapters. By default, the workflow uses
deterministic planning/research/review. Optional model output is supplementary,
unverified, and separate from cited local observations. No external model
transport is bundled.

### Backend and persistence (`backend/`, `database/`)

FastAPI validates request payloads and exposes system/model information,
inference, GPT training, fine-tuning, agent tasks, job status/history, and
knowledge document storage/search. Long-running operations use a single
background worker so they do not execute inside normal request handlers.
SQLAlchemy stores job progress/results and knowledge text. SQLite is the local
default; `NEXUS_DATABASE_URL` can select a PostgreSQL connection. Active Python
worker jobs are not resumed after a process restart and are marked failed on
the next startup.

### Dashboard (`frontend/`)

The React/Vite/TypeScript client calls the FastAPI endpoints for runtime status,
model catalog, task/chat progress, training, fine-tuning, agent information,
history, and text knowledge documents. It uses no external model provider by
default. Model downloads require explicit user consent from the fine-tuning
page.

## Data flow and safety boundaries

1. API requests are validated with Pydantic before scheduling or inference.
2. Training uses the bundled local sample corpus; callers cannot pass arbitrary
   filesystem paths through the public training request.
3. Agent research and report writes are constrained to the configured project
   root; file writes require human approval.
4. Model generation only loads the selected local checkpoint/adapter unless
   the fine-tuning request explicitly allows a Hugging Face download.
5. Knowledge-base text is stored in the configured SQL database and searched
   with SQL text matching; vector embeddings and retrieval injection are not
   implemented.

## Deliberate limitations

- External web search, unrestricted MCP server connections, and external model
  clients are not bundled.
- The database uses `create_all`; migrations are not yet provided.
- PostgreSQL URL support is implemented but has not been validated against a
  running PostgreSQL server.
- The local dashboard API has no authentication and should not be exposed to an
  untrusted network.
- The quality reviewer validates report structure, not factual truth.
