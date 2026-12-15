# NEXUS AI API

The local FastAPI service exposes model, training, agent, and knowledge-base
operations. OpenAPI documentation is available at `http://127.0.0.1:8000/docs`
while the server is running.

## Start the server (Windows PowerShell)

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

By default, the service binds to loopback and stores records in
`memory/nexus.sqlite3`. Set `NEXUS_DATABASE_URL` to a SQLAlchemy URL to select
another database. PostgreSQL URLs use the installed psycopg 3 driver, for
example:

```text
postgresql+psycopg://user:password@localhost:5432/nexus
```

Do not expose this development API to an untrusted network: authentication and
deployment hardening are not implemented. Agent file access is scoped to the
project workspace. Report writes require the explicit `approve_write` request
field; uncached model downloads are disabled unless the fine-tuning request
explicitly sets `allow_model_download`.
Local Host and browser Origin checks are enabled, but are not authentication.
Responses include `Cache-Control: no-store`; model-generation responses include
`unverified: true` and a verification warning because generated text is not
fact-checked.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Application and database health |
| `GET` | `/api/system` | Python, PyTorch, CUDA, GPU, and RAM details |
| `GET` | `/api/models` | Configured model identity and local availability |
| `POST` | `/api/models/generate` | Generate with the custom GPT, local pretrained model, or a local LoRA adapter |
| `POST` | `/api/models/generate/stream` | Same request body, streamed as Server-Sent Events (`token` chunks, then `done` with latency and time-to-first-token, or `error`) |
| `POST` | `/api/gpt/train` | Queue scratch-GPT training on the included local sample corpus |
| `GET` | `/api/gpt/training/{job_id}` | Poll training status, progress, loss history, and checkpoint path |
| `POST` | `/api/finetuning/train` | Queue LoRA/QLoRA using `configs/fine_tuning.json` |
| `GET` | `/api/finetuning/{job_id}` | Poll fine-tuning status and result |
| `POST` | `/api/agents/tasks` | Queue the local LangGraph workflow |
| `GET` | `/api/agents/tasks/{job_id}` | Poll agent status, result, execution log, and errors |
| `GET` | `/api/jobs/{job_id}` | Retrieve any background job |
| `GET` | `/api/history` | List recent API jobs |
| `GET` | `/api/agents` | List agent responsibilities |
| `GET` | `/api/knowledge` | List knowledge documents; optional `query` searches title/content |
| `POST` | `/api/knowledge` | Store a text document in the local database |
| `DELETE` | `/api/knowledge/{document_id}` | Remove a stored knowledge document |

Training and agent requests return HTTP `202` with a job ID. Poll its status
endpoint; states are `queued`, `running`, `completed`, and `failed`. Errors are
available in the `error` field. Training jobs run on a single worker so
concurrent training does not compete for the GPU; ordinary API requests remain
responsive. Fine-tuning uses the configured local sample data and model unless
the request explicitly authorizes model downloads.
The local worker accepts up to ten queued or running jobs; further submissions
receive HTTP `429` until an existing job finishes. Pretrained chat requests
whose conversation and requested output exceed the model context receive
HTTP `422` with guidance to shorten the conversation or reduce the output
length.

Example:

```powershell
$job = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/agents/tasks `
  -ContentType 'application/json' -Body '{"task":"Summarize local evidence."}'
Invoke-RestMethod -Uri "http://127.0.0.1:8000$($job.status_url)"
```

## Scope and limitations

- Database tables are created with SQLAlchemy `create_all`; schema migrations
  are not yet provided.
- PostgreSQL connectivity is supported by SQLAlchemy/psycopg but has not been
  exercised against a running PostgreSQL server.
- Knowledge documents are persisted and searchable with SQL text matching;
  vector embeddings and retrieval-augmented agent context are not implemented.
- API job state is persistent, but active Python worker tasks are not resumed
  after a process restart.
- The fine-tuning endpoint requires the configured base model to be cached
  unless `allow_model_download` is explicitly true.
- Model inference and agent-task model loading are offline-only. The
  `pretrained` inference provider uses the configured Hugging Face model and
  accepts up to 16 `user`/`assistant` messages; it never downloads uncached
  files automatically. Use the explicit CLI consent flag to cache a model
  before calling the API.
- Fine-tuned inference accepts an optional `adapter_path` only beneath
  `fine_tuning/adapters/`; this allows loading adapters created by API jobs
  without granting arbitrary filesystem access.
- Model output from the educational GPT is not a reliable general-purpose
  answer and is labeled accordingly in agent reports.

Pretrained chat request example:

```powershell
$body = @{
  provider = 'pretrained'
  prompt = 'Explain artificial intelligence.'
  messages = @(
    @{ role = 'user'; content = 'What is machine learning?' },
    @{ role = 'assistant'; content = 'A branch of AI.' },
    @{ role = 'user'; content = 'Explain artificial intelligence.' }
  )
  max_new_tokens = 100
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/models/generate `
  -ContentType 'application/json' -Body $body
```

## Streaming generation (Server-Sent Events)

`POST /api/models/generate/stream` accepts the same body as
`/api/models/generate`, including the optional sampling fields `top_p`
(nucleus sampling, 0–1) and `repetition_penalty` (1.0–2.0). The response is
`text/event-stream`:

```text
event: token
data: {"text": "Hel"}

event: done
data: {"model": {...}, "chunks": 24, "latency_ms": 2003.7, "time_to_first_token_ms": 478.3, ...}
```

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/api/models/generate/stream `
  -H "Content-Type: application/json" `
  -d '{\"provider\":\"custom_gpt\",\"prompt\":\"NEXUS AI is\",\"top_p\":0.9}'
```

The custom GPT streams byte tokens through an incremental UTF-8 decoder (KV
cached); Hugging Face models stream through `TextIteratorStreamer`.
