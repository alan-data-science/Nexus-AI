# Scratch GPT training and inference

The educational NEXUS GPT is a PyTorch decoder-only Transformer with byte
tokenization, causal multi-head attention, feed-forward blocks, normalization,
residual connections, and a language-model output head.

## Included data

The starter dataset is the small locally stored sample corpus at
`datasets/sample_corpus.txt`. It is an original educational sample dedicated
under CC0 1.0; provenance and license details are in
[datasets/README.md](../datasets/README.md). Training never downloads a corpus.

## Train from PowerShell

From the project root with `.venv` active:

```powershell
python -m scripts.train_gpt
```

The command reads `configs/tiny_gpt.json` and `configs/training.json`, chooses
CUDA when available to PyTorch, and writes weights and evaluation metrics to
`llm/checkpoints/tiny_gpt.pt` and `llm/checkpoints/tiny_gpt.metrics.json`.
Change `max_steps`, `batch_size`, or model dimensions in the JSON configs for a
smaller run. The sample configuration uses a 128-token context and a byte
vocabulary of 256.

Evaluate and generate:

```powershell
python -m scripts.evaluate_gpt
python -m scripts.generate_gpt --prompt "NEXUS AI is"
```

The dashboard submits the same training implementation as an asynchronous job
and displays step/loss progress. API training writes uniquely named checkpoints
under `llm/checkpoints/`.

## Architecture options

`GPTConfig` keeps the original GPT-2-style defaults (learned positions,
LayerNorm, GELU MLP, biases, untied head), so existing checkpoints still load.
`configs/modern_gpt.json` enables a LLaMA-style decoder:

| Option | Values | Notes |
|---|---|---|
| `position` | `learned`, `rope` | Rotary position embeddings applied to queries/keys |
| `norm` | `layernorm`, `rmsnorm` | RMSNorm as in LLaMA/Mistral |
| `mlp` | `gelu`, `swiglu` | Gated SiLU feed-forward |
| `tie_embeddings` | bool | Share input embedding and output head weights |
| `bias` | bool | Remove biases from linear/norm layers |

Attention uses `torch.nn.functional.scaled_dot_product_attention` (fused
Flash/memory-efficient kernels where supported). Generation uses a per-layer
KV cache and supports temperature, top-k, top-p, and repetition penalty.

```powershell
python -m scripts.train_gpt --model-config configs/modern_gpt.json --checkpoint llm/checkpoints/modern_gpt.pt
python -m scripts.train_gpt --checkpoint llm/checkpoints/modern_gpt.pt --resume --max-steps 400
```

## Training features

- Linear warmup + cosine decay (`warmup_steps`, `lr_schedule`, `min_lr_ratio`).
- Gradient accumulation and gradient-norm clipping.
- bf16/fp16 autocast on CUDA (`mixed_precision`: `auto`, `bf16`, `fp16`, `off`),
  with a gradient scaler for fp16.
- AdamW (β=0.9/0.95) with weight decay only on matrix weights.
- Exact resume: optimizer state, step, loss history, and CPU/CUDA RNG state.
- Each checkpoint stores a manifest: device, precision, PyTorch/Python
  versions, parameter count, resolved training config, and dataset SHA-256.
- Logged learning rate, gradient norm, and tokens/second.

## Benchmarks

`python -m scripts.benchmark` measures KV-cache decoding speed and trains both
architectures with the same budget, writing `docs/benchmark_results.json`.

## Hardware expectations

The default 875,520-parameter network is intentionally small. A CUDA GPU is
optional; the software falls back to CPU. GPU memory use depends on context,
batch size, architecture, and PyTorch. Start with the small configuration and
reduce batch size or dimensions if memory is constrained. Do not infer the
PyTorch CUDA build version from the NVIDIA driver version.

## Model limits

The included dataset is far too small to teach broad language abilities. A
successful loss decrease confirms the training loop is functioning; it does
not establish factuality, instruction-following quality, or commercial-LLM
capability. Treat generated text as an educational demonstration.

The separate existing-model LoRA pipeline is documented in
[FINE_TUNING.md](FINE_TUNING.md).
