# NEXUS AI

[![CI](https://github.com/alan-data-science/Nexus-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/alan-data-science/Nexus-AI/actions/workflows/ci.yml)

A local LLM engineering platform: a **12M-parameter language model pretrained
from scratch** on 552M tokens with my own PyTorch Transformer, LoRA
fine-tuning of SmolLM2, a retrieval-grounded LangGraph agent, and a FastAPI +
React dashboard with streaming generation. Everything runs on one 4 GB laptop
GPU.

```text
Prompt: Once upon a time
Once upon a time, there was a little girl named Lily. Lily loved to play with
her toys in her room. One day, she found a needle in her mom's sewing box. She
knew it was not safe for her to play with.
```

*Unedited sample from the scratch model (temperature 0.8, top-k 40, top-p 0.95).*

## Pretraining result: TinyStories

| | |
|---|---|
| Model | LLaMA-style decoder (RoPE, RMSNorm, SwiGLU, tied embeddings), 6 layers, 6 heads, width 384, **12,194,688 parameters** |
| Tokenizer | Byte-level BPE trained for this project, 4,096 tokens (about 4.0 bytes per token) |
| Data | [TinyStoriesV2-GPT4](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0): 552.5M training tokens, 5.58M validation tokens, stored as a disk-backed `uint16` memmap |
| Training | 30,000 steps × 32 × 256 = **246M tokens**, AdamW, 1,000-step warmup + cosine decay, bf16, gradient clipping |
| Hardware | NVIDIA RTX 3050 Laptop GPU (4 GB), about **54,000 tokens/s**, **85 minutes**, 2 GB VRAM |
| Result | **Validation loss 1.349, perplexity 3.85** on the *entire* held-out split (5.58M tokens); 0.48 bits per byte |

Train and validation loss stayed within 0.02 of each other throughout, so the
model generalizes rather than memorizes. The weights (46.5 MB) are not stored
in git; reproduce them with:

```powershell
python -m scripts.prepare_tinystories --download   # ~2.2 GB, tokenizer + memmap encoding
python -m scripts.train_tinystories                 # resumable: add --resume
python -m scripts.generate_gpt --checkpoint llm/checkpoints/tinystories.pt --prompt "Once upon a time"
```

More samples:

```text
Prompt: The little robot was sad because
The little robot was sad because it could not play with the toy. It wanted to
make a new friend. So, the little robot went outside and called out to the toy,
"Hi, I am a robot. Do you want to play?" The toy looked at the robot and said,
"Yes, I want to play with you!"

Prompt: Lily wanted to fly a kite, but
Lily wanted to fly a kite, but she knew it was dangerous. She told Max to stay
away. Max listened to her and stayed away from the dangerous kite. They played
together and had a fun day.
```

Known limits: the model writes simple children's stories only (that is its
whole training distribution), sometimes repeats a phrase or loses a plot
thread in longer outputs, and has a 256-token context.

## What is implemented

NEXUS AI is an educational LLM engineering platform. **Milestones 1–8 are
implemented for local development and integration testing**:

- Hardware/runtime discovery for Python, PyTorch, CUDA, NVIDIA GPU/VRAM, and RAM.
- A configurable, small GPT-style decoder-only Transformer implemented in
  PyTorch, including token and positional embeddings, causal multi-head
  self-attention, feed-forward blocks, layer normalization, residual paths, and
  vocabulary logits.
- A UTF-8 byte tokenizer, a documented tiny sample corpus, train/validation
  splitting, an AdamW next-token training loop, loss tracking, checkpoint
  saving/loading, held-out evaluation, and autoregressive text generation.
- Hugging Face instruction fine-tuning with LoRA, optional guarded QLoRA, a
  local sample dataset, adapter evaluation/loading, and explicit model-download
  consent.
- A LangGraph local research/report workflow with specialized agents,
  structured outputs, workspace-safe tools, explicit file-write approval, and
  SQLite execution history.
- A common model interface for the custom GPT, local pretrained SmolLM2,
  fine-tuned adapters, and explicitly injected external providers.
- Separate local-model chat and LangGraph task modes. Chat keeps a bounded
  conversation in the browser session; agent file writes still require
  explicit approval. Model-generated answers are marked unverified, and
  optional analyst supplements are off by default.
- A FastAPI service with persistent SQLite/PostgreSQL-compatible records,
  validated model/agent endpoints, and background training job status.
- A React/Vite/TypeScript dashboard connected to live system, model, training,
  agent, history, and local knowledge-base endpoints.

## Highlights (v0.2)

| Area | What is implemented |
|---|---|
| **Model architecture** | From-scratch decoder in PyTorch with switchable GPT-2 or LLaMA-style blocks: RoPE, RMSNorm, SwiGLU, weight tying, bias-free layers, fused `scaled_dot_product_attention` |
| **Inference** | Per-layer **KV cache** with exact sliding-window fallback; temperature, top-k, **top-p**, repetition penalty; token streaming with incremental UTF-8 decoding |
| **Training** | Warmup + cosine LR, gradient accumulation, gradient clipping, **bf16/fp16 AMP**, decoupled weight decay, **bit-exact resume** (optimizer + RNG), reproducibility manifest with dataset SHA-256 |
| **Fine-tuning** | Hugging Face PEFT **LoRA / QLoRA** on SmolLM2-135M-Instruct: 460,800 trainable parameters (0.34%), response-only loss masking, chat-template formatting shared by training and inference |
| **Retrieval / agents** | **Okapi BM25** passage retrieval (Markdown sections, Python functions/classes via `ast`), typo correction, and **extractive answers with line-level citations**, so agent answers are quoted rather than generated; feeds a 5-node **LangGraph** workflow with human-approved writes |
| **Serving** | FastAPI with background jobs, SQLite/PostgreSQL, and **Server-Sent Events streaming** (time-to-first-token and latency reported) |
| **Frontend** | React 19 + TypeScript dashboard with live streaming chat, model cards, and report export (Markdown, HTML, PDF) |
| **Engineering** | 76 pytest tests (cache equivalence, causality, bit-exact resume, BPE/memmap pipeline, retrieval answers, SSE, UTC timestamps), ruff, GitHub Actions CI that also builds and smoke-tests the Docker stack |

### Measured results

From `python -m scripts.benchmark` on an RTX 3050 Laptop GPU (4 GB) and its
host CPU. Full output is in [docs/benchmark_results.json](docs/benchmark_results.json).

| KV-cache decoding (10.7M params, 512 tokens) | Uncached | Cached | Speedup |
|---|---:|---:|---:|
| CPU | 27.2 tok/s | 184.9 tok/s | **6.8x** |
| CUDA (batch 1) | 139.3 tok/s | 150.9 tok/s | 1.08x |

On the GPU, batch-1 decoding of a model this small is limited by kernel-launch
overhead, not by attention compute, so the cache helps much less there. The
CPU result shows the O(T²) → O(T) saving.

| Same 300-step budget on the sample corpus | Params | Val loss | Val perplexity |
|---|---:|---:|---:|
| GPT-2 style (`configs/tiny_gpt.json`) | 875,520 | 2.587 | 13.28 |
| LLaMA style (`configs/modern_gpt.json`) | 836,736 | **2.520** | **12.43** |

The LLaMA-style model reaches lower validation loss with 4% fewer parameters.
The corpus is tiny, so treat this as a sanity check, not a research claim.

```powershell
python -m pytest                    # 76 tests
python -m scripts.benchmark         # reproduce the tables above
docker compose up --build           # API + dashboard at http://localhost:8080
```

The scratch model is educational and is not a replacement for commercial LLMs.
Checkpoints are produced locally by the training commands and are not committed. Uncached
pretrained weights are not downloaded automatically; SmolLM2-135M-Instruct
was explicitly downloaded for this workspace. The agent workflow is workspace local; its optional model-generated
supplemental analysis can be enabled per task and is not fact-checked.
External web search and public-service deployment hardening remain future work.

## Requirements

- Windows 10/11, Python 3.10+ and pip.
- PyTorch 2.2 or newer.
- `psutil` for system memory reporting.
- An NVIDIA GPU is optional; the model can run on CPU.

Use the existing CUDA-enabled `.venv` from PowerShell. Do not activate `.venv-1`
for GPU work; it has a CPU-only PyTorch installation. Create `.venv` only if it
does not already exist:

```powershell
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.13 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch, numpy; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), numpy.__version__)"
```

The installed PyTorch build must include CUDA support for model computation on
an NVIDIA GPU. The dependency installation keeps the already installed
CUDA-enabled PyTorch when it satisfies `requirements.txt`; verify the printed
CUDA availability after installation. The reported PyTorch CUDA build version
is separate from the NVIDIA driver version shown by `nvidia-smi`. The hardware
report distinguishes an NVIDIA GPU visible to `nvidia-smi` from CUDA actually
available to the installed PyTorch build.

## Milestones 1–3 commands

Run hardware detection from the project root:

```powershell
python -m scripts.detect_hardware
```

Run the focused model tests:

```powershell
python -m pytest
```

Train the tiny model on the included local sample corpus:

```powershell
python -m scripts.train_gpt
```

The command uses `configs/tiny_gpt.json` and `configs/training.json`, chooses
CUDA only when available to PyTorch, and writes weights and loss history under
`llm/checkpoints/` (ignored by Git). The default is 200 steps; edit the JSON
training config for a shorter smoke run or a different batch size. The starter
model has 875,520 parameters. Training time depends on the CPU/GPU and PyTorch
build. In the verified `.venv`, CUDA is available and the RTX 3050 can be used;
the system Python and `.venv-1` have CPU-only PyTorch.

Evaluate the saved checkpoint on the deterministic validation split:

```powershell
python -m scripts.evaluate_gpt
```

Generate a sample from the checkpoint:

```powershell
python -m scripts.generate_gpt --prompt "NEXUS AI is"
```

The dataset is a small original, locally stored educational corpus; provenance
and its CC0 1.0 dedication are documented in
[datasets/README.md](datasets/README.md). The byte tokenizer uses all 256 byte
values, so the model configuration's `vocab_size` must remain 256 for this
tokenizer.

## Fine-tuning a Hugging Face model

The separate LoRA pipeline is documented in [docs/FINE_TUNING.md](docs/FINE_TUNING.md).
It uses the small Apache-2.0 SmolLM2 135M instruct model and a local CC0 sample
dataset. Model files are not downloaded unless explicitly allowed:

```powershell
python -m scripts.finetune_llm --allow-model-download
python -m scripts.evaluate_finetuned
python -m scripts.generate_finetuned --prompt "Explain causal attention."
```

For optional 4-bit QLoRA, first verify platform compatibility and install
`requirements-qlora.txt`, then add `--use-4bit` to the training command.

## Run the local agent workflow

The LangGraph workflow searches text files only within the selected workspace.
It does not use external web search. File writes require an explicit approval
flag and stay under `docs/generated/`:

```powershell
python -m scripts.run_agent_task "Summarize evidence about causal attention"
python -m scripts.run_agent_task "Research causal attention and save a report" --approve-write
```

Execution history is stored in the ignored `memory/task_history.sqlite3`.
See [docs/AGENT_WORKFLOW.md](docs/AGENT_WORKFLOW.md) for node behavior and
current limitations.

To opt into analysis using the custom checkpoint selected in
`configs/model.json`:

```powershell
python -m scripts.run_agent_task "Analyze evidence about causal attention" --model-config configs/model.json
```

The default `configs/model.json` selects the local SmolLM2-135M-Instruct model
for optional analyst supplementation. To cache an uncached base model, the
command-line path requires explicit download consent:

```powershell
python -m scripts.run_agent_task "Explain artificial intelligence" --model-config configs/model.json --allow-model-download
```

The supplemental model output is identified in the report and is not presented
as verified fact. Configure the custom checkpoint, a local fine-tuned adapter,
or an external provider through the same interface as described in
[docs/MODEL_INTEGRATION.md](docs/MODEL_INTEGRATION.md).

## Run the API

Start the local backend from PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

API reference and examples are in
[docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md); interactive OpenAPI docs
are served at `http://127.0.0.1:8000/docs`.

## Start the local app with one click

On Windows, double-click [Start NEXUS AI.bat](./Start%20NEXUS%20AI.bat) in the
project folder. It starts the API and dashboard using the existing `.venv` and
frontend dependencies, waits for both local services, then opens the dashboard
in your browser. It does not install packages or download models. If frontend
dependencies are missing, run `npm ci` once from `frontend/` and try again.

Opening a folder in File Explorer only opens that folder; Windows does not run
programs when a folder is clicked. Double-click the launcher file inside it.
The API and frontend consoles stay minimized while the app runs; close both
console windows to stop the services.

## Run the dashboard

With the API running in a separate terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. The dashboard uses the Vite development proxy for
the local API. See [frontend/README.md](frontend/README.md) for build and lint
commands.

On the AI Chat page, **Model chat** calls the locally cached SmolLM2 model
directly. **Agent task** submits to the five-node LangGraph workflow; model chat
does not read workspace files or call tools.

Use the model directly:

```python
from llm.model import GPTConfig, GPTLanguageModel
from llm.tokenizer import ByteTokenizer

config = GPTConfig.from_json("configs/tiny_gpt.json")
model = GPTLanguageModel(config)
token_ids = ByteTokenizer().encode("NEXUS AI")
```

The starter configuration has 4 layers, 4 attention heads, width 128, and a
128-token context. Adjust model and training settings to fit available memory.
Model weights and generated checkpoints remain outside source control. The
included sample is for learning the training mechanics and is far too small to
produce a generally capable language model.

## Documentation

- [Windows installation](docs/INSTALLATION.md)
- [Architecture and data flow](docs/ARCHITECTURE.md)
- [Scratch GPT training](docs/MODEL_TRAINING.md)
- [Hugging Face fine-tuning](docs/FINE_TUNING.md)
- [Agent workflow](docs/AGENT_WORKFLOW.md)
- [Model integration](docs/MODEL_INTEGRATION.md)
- [API reference](docs/API_DOCUMENTATION.md)
- [Deployment and security boundaries](docs/DEPLOYMENT.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Dashboard setup](frontend/README.md)

## Milestone status

1. **Foundation and tiny GPT** — complete.
2. **Tokenizer, training, evaluation, and generation** — complete.
3. **Hugging Face instruction fine-tuning with PEFT/LoRA** — implemented;
   requires explicit model download to execute against uncached weights.
4. **LangGraph workflow and permissioned tools** — implemented for local
   workspace research/report tasks; external web search and LLM-backed planning
   remain pending.
5. **Model interface and agent integration** — implemented for optional
   model-generated supplemental analysis.
6. **FastAPI services and database integration** — implemented with a local
   SQLite default, PostgreSQL URL support, and queued long-running jobs.
7. **React/Vite dashboard** — implemented with live API-backed pages for
   operations, chat, agents, training, models, knowledge, and history.
8. **Integration testing and documentation** — complete for the local
   development workflow. Python tests, frontend build/lint, and browser/API
   smoke checks have been run. Production deployment hardening remains future
   work; see [Deployment](docs/DEPLOYMENT.md).

Large corpora are never downloaded automatically: `prepare_tinystories`
downloads only with an explicit `--download` flag. Training status and
limitations are reported as measured, not implied.
