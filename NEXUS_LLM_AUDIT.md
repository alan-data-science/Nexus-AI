# NEXUS-LLM Technical Audit

**Audit date:** 2026-12-08  
**Scope:** Existing scratch-GPT implementation, its saved checkpoint, local
training data, evaluation, inference, and hardware behavior. No application
code was changed, no pretrained model was downloaded, and the existing
checkpoint was not overwritten.

> **Historical document.** This audit describes the project as of 2026-12-08.
> Its recommendations have since been implemented; current behavior is
> documented in [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md) and
> [docs/CONCEPTS.md](docs/CONCEPTS.md).

## Resolution status (2026-12-15)

| Audit finding | Resolution |
|---|---|
| No training manifest in checkpoints | Checkpoints store a manifest: device, precision, software versions, parameter count, training config, dataset SHA-256 |
| Seed set after model construction | Seed is now set before the model is built |
| Optimizer state saved but no resume path | Exact resume implemented (`--resume`): optimizer, step, history, and CPU/CUDA RNG state, verified bit-for-bit by a test |
| Tiny, repetitive corpus only | A 12.2M-parameter model was pretrained on TinyStoriesV2 (552M tokens) with a 4,096-token BPE tokenizer |
| Evaluation ran with autograd; no clipping or LR schedule | Evaluation uses `torch.no_grad()`; gradient clipping, warmup + cosine decay, and mixed precision were added |
| Incoherent samples | The TinyStories model produces readable short stories; samples are in the README |

The rest of this document is the original audit, unchanged.

## Executive conclusion

**NEXUS has a genuinely trained custom GPT-style model, but only a very small
educational one.** The saved `tiny_gpt.pt` checkpoint records step 200, ten
training/validation measurements, and AdamW state for all 54 parameter
tensors, with each optimizer step at 200 and nonzero first- and second-moment
values. The corresponding run record reports 200 training steps on CPU.
Logged losses fall substantially, and the checkpoint loads and generates text
in fresh processes.

This verifies that the implemented model was optimized on its sample corpus.
It does **not** make it a useful general-purpose assistant: it has 875,520
parameters, was trained on only a few thousand bytes of repetitive text, and
its generated samples are visibly incoherent.

The checkpoint itself does not record the training device or the original
pre-training weights. Device attribution therefore comes from the earlier
executed-run record, not from checkpoint metadata; a bitwise before/after
comparison for that historical run is unavailable. A separate, non-checkpoint
GPU experiment during this audit independently verified that the training loop
executes on CUDA and changes weights.

## Architecture findings

Sources: [transformer.py](llm/model/transformer.py),
[attention.py](llm/model/attention.py),
[config.py](llm/model/config.py), and
[byte_tokenizer.py](llm/tokenizer/byte_tokenizer.py).

| Component | Finding |
|---|---|
| Tokenizer | `ByteTokenizer` encodes UTF-8 bytes as IDs 0–255. It has no learned vocabulary, special tokens, or end-of-sequence token. Decoding replaces incomplete/invalid UTF-8 byte sequences. |
| Token embeddings | Learned `nn.Embedding(256, 128)` table. |
| Positional embeddings | Learned absolute position embeddings, limited to 128 positions. |
| Causal self-attention | One combined QKV linear projection; scaled dot-product scores; lower-triangular causal mask blocks future positions. |
| Multi-head attention | Four heads of 32 dimensions each, followed by an output projection. Attention weights and projected residual output use dropout. |
| Feed-forward | Position-wise 128 → 512 → 128 MLP with GELU and dropout. |
| Layer normalization | Pre-normalization before attention and MLP, plus final layer normalization. |
| Residual connections | Explicit residual addition around both attention and feed-forward sublayers. |
| Transformer blocks | Four decoder blocks, composed sequentially. |
| Language-model head | Linear projection from 128 hidden dimensions to 256 byte-token logits at every input position. Embeddings and output head are not tied. |

The configured model has **875,520 parameters**, a maximum sequence length of
128, and dropout 0.1. The model returns logits shaped
`(batch, sequence, 256)`. The causal-mask test changes future input positions
and verifies earlier attention outputs do not change. This is a functional
architecture check, not a model-quality test.

## Training implementation

Sources: [data.py](llm/training/data.py),
[batches.py](llm/training/batches.py),
[config.py](llm/training/config.py),
[loop.py](llm/training/loop.py), and
[train_gpt.py](scripts/train_gpt.py).

- Loads the local text file and encodes it with the byte tokenizer; it does not
  fetch datasets.
- Splits the ordered token stream into a contiguous 90% training prefix and
  10% validation suffix.
- Samples random fixed-length windows from each split. Targets are shifted
  inputs: each input byte is trained to predict the next byte.
- Flattens all position logits and targets for cross-entropy loss.
- Performs `zero_grad`, `backward`, and `AdamW.step` updates. The checked-in
  training settings use batch size 8, 200 steps, learning rate 0.0003, weight
  decay 0.01, evaluation every 20 steps, and eight sampled batches per
  train/validation evaluation.
- Records sampled train and validation loss at steps 20 through 200.
- Saves model configuration, parameters, optimizer state, step, history, and
  tokenizer name. Saves are written to a temporary file and atomically
  replaced. Loading uses `weights_only=True` and supports device mapping.

Notable limitations: the loss estimates during training are sampled minibatch
averages rather than full-split metrics; training evaluation does not disable
autograd, which is unnecessary overhead. The training seed is set inside
`train_model`, after the CLI has initialized the model, so initial weight
creation is not reproducible from that seed alone. Optimizer state is saved,
but there is no training-resume path that restores it.

## Dataset and split

The dataset is [`sample_corpus.txt`](datasets/sample_corpus.txt), an original,
short, repetitive educational text. Its provenance documentation
([datasets/README.md](datasets/README.md)) identifies it as CC0 1.0 and states
that it contains no downloaded material or personal data.

The file is 3,080 bytes on disk with Windows CRLF line endings. Python text
loading normalizes the 49 CRLF pairs, so the tokenizer receives **3,031 byte
tokens**:

- Training split: 2,727 tokens; 2,726 next-token targets evaluated.
- Validation split: 304 tokens; 303 next-token targets evaluated.

The held-out data is only the tail of this same small document. Its repetitious
content and shared source make it a weak estimate of generalization to new
text.

## Actual training and checkpoint evidence

Checkpoint: [`tiny_gpt.pt`](llm/checkpoints/tiny_gpt.pt)  
Sidecar loss log:
[`tiny_gpt.metrics.json`](llm/checkpoints/tiny_gpt.metrics.json)

Evidence observed:

- Checkpoint size: **10,571,847 bytes**.
- Metadata reports step **200**, ten history entries, tokenizer
  `utf8-byte-v1`, and the 4-layer, 4-head configuration above.
- The optimizer state contains 54 parameter entries. Every entry reports step
  200; all 54 have nonzero `exp_avg` and `exp_avg_sq` tensors.
- History records train loss falling from **4.0878 at step 20** to **2.4120
  at step 200**. Sampled validation loss falls from **4.0864** to **2.6924**.
- The earlier executed-run record reports **200 CPU steps** on this corpus.
  The checkpoint does not itself persist a device field, so this historical
  attribution is not independently recoverable from the checkpoint.

The combination of recorded steps, per-parameter AdamW state, nonzero moments,
and falling losses is consistent with actual training, not merely an
initialized model saved to disk. The original weights from before those 200
steps were not saved, so the exact historical parameter delta cannot be
recomputed.

### Non-destructive CUDA training probe

To verify GPU training behavior without touching the saved checkpoint, a new
model was trained for three steps on CUDA with `checkpoint_path=None`:

- Device: `cuda:0`, NVIDIA GeForce RTX 3050 Laptop GPU.
- All 54 parameter tensors changed; aggregate L2 parameter delta: **0.5957**.
- Probe train loss: **5.3148 → 5.0306**; probe validation loss:
  **5.2870 → 5.0376**.
- Peak PyTorch allocation: **51.28 MiB**; peak reserved: **56.00 MiB** of
  4,095.5 MiB reported total VRAM.
- The probe took 1.962 seconds. These are measurements of this separate
  three-step test, **not** the historical 200-step checkpoint run.

## Evaluation

The saved checkpoint was loaded on CPU and evaluated over every next-token
target in each ordered split. The project's evaluation CLI was also run on
CUDA and returned the same validation result within floating-point tolerance.

| Evaluation | Cross-entropy (nats/byte-token) | Perplexity | Targets |
|---|---:|---:|---:|
| Full training split | 2.4261 | 11.3141 | 2,726 |
| Full validation split | 2.5948 | 13.3933 | 303 |

The validation perplexity is `exp(validation_loss)` for this 256-way byte
tokenizer. It is not directly comparable to word-token or subword-token
perplexities from other language models.

The recorded sampled validation loss trends downward through step 200 and the
full-split validation loss is only modestly higher than training loss. This
does not show a clear validation-loss overfitting reversal in the available
200-step run, but the tiny, contiguous, repetitive validation tail cannot
support a robust overfitting or generalization conclusion.

## Inference and sampling

Implementation: [generation.py](llm/inference/generation.py),
[generate_gpt.py](scripts/generate_gpt.py), and the configured model selection
in [model.json](configs/model.json).

The documented generation command was run in three fresh Python processes,
each loading the saved checkpoint on CUDA with temperature 0.8 and top-k 40:

```text
Prompt: NEXUS AI is
NEXUS AI isowoscouocperacow m p ar CPplion iiseded maceenst

Prompt: The model learns
The model learns th st ce, wicapon ayte ch smed serabGepline vor

Prompt: Training starts
Training startshe ars ca URenig UTraraond chend montors mond an
```

The samples demonstrate that generation runs, but are mostly incoherent.
Generation truncates context to the most recent 128 tokens, divides logits by
temperature, optionally masks logits below the top-k threshold, then samples
with `torch.multinomial`.

Sampling behavior was checked against the loaded checkpoint: with one new
token, top-k 1 selected the highest-logit token; with top-k 40, the sampled
token was in the model's top 40. For the same next-token logits, entropy
increased from **0.5354 nats at temperature 0.2**, to **2.5888 at 0.8**, to
**4.3059 at 1.5**, confirming that higher temperature flattens this
distribution.

For a fresh-application check, a new FastAPI `TestClient` app instance was
started in a separate Python process with an isolated in-memory database. Its
health endpoint returned 200, and `/api/models/generate` returned 200 with
provider `custom_gpt` and the saved checkpoint path. This verifies fresh app
startup and checkpoint loading; the already-running development server was
not stopped and restarted.

## Hardware

Current audit environment, measured with the project's detector:

- Windows 11; Python **3.13.12**, executable
  `.venv\Scripts\python.exe`.
- PyTorch **2.13.0+cu130**; CUDA available; PyTorch CUDA build **13.0**.
- NVIDIA GeForce RTX 3050 Laptop GPU, **4,095 MiB** total reported VRAM.
- System RAM: **16,051 MiB** total and **2,864 MiB** available at measurement.
- `nvidia-smi` reported driver 610.91 and 834 MiB GPU memory in use at an idle
  snapshot, with 0% utilization; the visible processes were desktop/browser
  applications, not a training Python process.

The historical 200-step run used CPU according to its run record, so it did
not use NVIDIA GPU compute or consume training VRAM. The separate CUDA probe
above confirms the current environment can train this small model on the GPU.
Both the training CLI and training loop select CUDA when available and
otherwise fall back to CPU; callers may also pass a device explicitly. The
checkpoint loader maps model state to the requested device.

## Checkpoint integrity and restart behavior

The checkpoint's SHA-256 was
`7652820dd546e8546337d9b89034a97a8cdbe99bbff200a2bf9491c319d6e00a` before
and after evaluation and inference; the file remained unchanged. Fresh CLI
processes and a fresh FastAPI app instance successfully loaded it and
generated output.

Checkpoint metadata does **not** include the training device, dataset path or
digest, complete training configuration, hardware/software manifest, or
initial weights. Consequently, those run details must be taken from external
logs/configuration, and the checkpoint alone cannot verify the historical
device or reproduce the initial-to-final parameter delta.

## Missing functionality and recommended next steps

No correctness failure was found in the audited architecture, checkpoint
loading, or inference path. The following limits remain:

1. Persist a training manifest in each checkpoint: dataset identity/digest,
   resolved configuration, seed, device, software versions, and run metadata.
2. Seed before model construction and record RNG state for reproducibility.
3. Implement and test true optimizer/scheduler/RNG checkpoint resume; optimizer
   state is currently saved but not restored by the training CLI.
4. Evaluate on a separate, larger, licensed validation corpus and report
   tokenization-aware metrics. Keep this tiny corpus for smoke tests only.
5. Consider `torch.no_grad()` for training-time evaluation and add optional
   gradient clipping or learning-rate scheduling if longer runs justify it.
6. Assess generation with qualitative examples and task-appropriate tests;
   loss, perplexity, and passing unit tests do not establish useful language
   ability.

The 13 focused GPT, training, checkpoint, and inference tests run during this
audit passed. They verify implementation behavior, not output quality.
