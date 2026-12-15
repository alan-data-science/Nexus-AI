# Hugging Face LoRA fine-tuning

NEXUS keeps Hugging Face adapter tuning separate from the scratch-built GPT.
The default is `HuggingFaceTB/SmolLM2-135M-Instruct`, a 135M-parameter model
whose [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
states Apache 2.0 licensing. The model card also notes English-centric output
and possible factual errors; review the card and license for your intended use.

The local JSONL sample is original, CC0 1.0 instructional content. It is
deliberately tiny and only exercises the pipeline. It is not useful training
data for a production assistant.

## Setup and safety

Use the project's CUDA-enabled `.venv` and install the standard dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The pipeline runs from cache by default. It does not fetch model weights or
config files unless `--allow-model-download` is explicitly supplied. Model
loading checks available VRAM/RAM against a conservative estimate before
loading weights. On the RTX 3050, the selected 135M model is a suitable small
starting point; reduce `max_seq_len` or `batch_size` if the check reports
insufficient memory. CPU training is supported with higher memory/time costs.

Optional 4-bit QLoRA requires a compatible CUDA runtime and bitsandbytes:

```powershell
python -m pip install -r requirements-qlora.txt
```

The implementation verifies that CUDA and bitsandbytes can load before
requesting 4-bit weights. If either check fails, use ordinary LoRA instead.
See the [bitsandbytes platform matrix](https://huggingface.co/docs/bitsandbytes/en/installation)
before installing; PyTorch's CUDA wheel version, driver, GPU capability, OS,
and bitsandbytes wheel support are distinct compatibility facts.

## Train, evaluate, and generate

Start supervised fine-tuning with the included small local dataset:

```powershell
python -m scripts.finetune_llm --allow-model-download
```

Pass `--use-4bit` only after installing and verifying the optional QLoRA
dependency. Training reports step/loss progress, evaluates the untouched base
model and trained adapter on the same held-out split, then saves only the
adapter and tokenizer under `fine_tuning/adapters/`. The output contains
`training_results.json` with configuration, resource estimate, and loss history.
Adapter weights are ignored by Git.

```powershell
python -m scripts.evaluate_finetuned
python -m scripts.generate_finetuned --prompt "Explain causal attention."
```

For an already cached base model, omit `--allow-model-download`. Change
`configs/fine_tuning.json` to select another compatible causal model or local
model directory. The chosen model must support a chat template or fall back to
plain instruction/response formatting. User prompt tokens are masked from the
supervised loss; only response tokens contribute.

Ordinary tests do not download models. Model-backed training/evaluation requires
the explicit download flag (or a complete local model cache) and enough memory.
