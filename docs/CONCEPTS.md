# Key concepts explained

Plain-language explanations of the techniques used in NEXUS AI, with pointers
to where each one lives in the code. Useful as study notes for interviews.

## Language model pretraining (next-token prediction)

A language model is trained to predict the next token given all previous
tokens. Training text is cut into windows, the model outputs a probability for
every vocabulary token at every position, and the loss is the cross-entropy
between those predictions and the actual next tokens. Lower loss means better
predictions; perplexity is `exp(loss)`. In this project the loop is in
`llm/training/loop.py` and TinyStories pretraining is run by
`scripts/train_tinystories.py`.

## Transformer decoder and causal self-attention

A decoder-only Transformer stacks blocks of self-attention and a feed-forward
network, each wrapped in a residual connection with normalization before it
(pre-norm). Self-attention lets every token look at earlier tokens: each token
produces a query, key, and value vector, and attention weights come from
query-key dot products. A causal mask stops tokens from seeing the future, so
the model can be trained on whole sequences at once while still predicting
left to right. NEXUS uses PyTorch `scaled_dot_product_attention`, which can
dispatch to fused Flash Attention kernels. See `llm/model/attention.py` and
`llm/model/transformer.py`.

## KV cache

During generation, each new token needs attention over all previous tokens.
Without a cache the model recomputes keys and values for the whole sequence
at every step, so the cost of each step grows with sequence length. A KV cache
stores the keys and values of earlier tokens, so each step only processes the
newest token and reuses the rest. In NEXUS the `KVCache` class in
`llm/model/attention.py` keeps per-layer keys and values, and
`llm/inference/generation.py` uses it. The benchmark measured 6.8x faster CPU
decoding; on the GPU the gain was only 1.08x because a small model at batch
size 1 is limited by kernel-launch overhead rather than compute.

## Rotary position embeddings (RoPE)

Attention by itself does not know token order, so position information must
be added. The original GPT learns one position vector per index. RoPE instead
rotates each query and key vector by an angle that depends on its position, so
the attention score between two tokens depends on their relative distance.
RoPE has no learned position parameters and is used by LLaMA, Mistral, and
Qwen. See `rotary_tables` and `apply_rotary` in `llm/model/attention.py`.

## RMSNorm and SwiGLU

RMSNorm normalizes activations by their root-mean-square without subtracting
the mean, which is simpler and slightly faster than LayerNorm while working
just as well. SwiGLU is a gated feed-forward layer: one projection passes
through a SiLU activation and multiplies a second projection, which improves
quality at the same parameter count. Both are standard in LLaMA-style models.
See `RMSNorm` and `SwiGLUFeedForward` in `llm/model/transformer.py`; enable
them with `configs/modern_gpt.json` or `configs/tinystories_model.json`.

## Weight tying

The input embedding table and the output projection both map between tokens
and hidden vectors, so they can share one weight matrix. Tying saves
parameters (4096 x 384 here) and often improves small models. Enabled with
`tie_embeddings` in the model config.

## BPE tokenizer (byte pair encoding)

A tokenizer converts text into integer token IDs. Byte-level BPE starts from
the 256 possible bytes, so any text can be encoded, then repeatedly merges the
most frequent adjacent pair into a new token until the vocabulary reaches the
target size. Common words become single tokens, which shortens sequences:
the NEXUS TinyStories tokenizer averages about 4 bytes per token, so the model
sees four times more text per step than with the byte tokenizer. See
`llm/tokenizer/bpe_tokenizer.py` and `scripts/prepare_tinystories.py`.

## Memory-mapped training data

The 2.2 GB TinyStories text is tokenized once into a flat `uint16` binary file.
Training opens it with `numpy.memmap`, so only the windows actually sampled are
read from disk and the dataset never needs to fit in RAM. See
`llm/training/binary_data.py`.

## Learning-rate warmup and cosine decay

Early in training the weights are random and large updates are unstable, so
the learning rate rises linearly from zero during warmup. Afterwards it follows
a cosine curve down to a small minimum, taking big steps early and fine steps
at the end. See `learning_rate_at` in `llm/training/loop.py`.

## Gradient clipping, accumulation, and mixed precision

Gradient clipping rescales gradients whose total norm exceeds a threshold,
preventing rare huge updates from destabilizing training. Gradient
accumulation sums gradients over several small batches before one optimizer
step, simulating a larger batch on limited GPU memory. Mixed precision runs
most math in bf16 or fp16, which is faster and uses less memory on modern GPUs;
fp16 needs a gradient scaler to avoid underflow. All three are in
`llm/training/loop.py` and configured in the training JSON files.

## Checkpointing and exact resume

A checkpoint stores model weights, optimizer state, step, loss history, and
random-number-generator state, so an interrupted run continues exactly where
it stopped. NEXUS checkpoints also store a manifest with device, software
versions, and a dataset fingerprint for reproducibility. See
`llm/checkpoints.py`.

## Sampling: temperature, top-k, top-p, repetition penalty

The model outputs a probability for every token; sampling picks one.
Temperature scales randomness (lower is more predictable). Top-k keeps only
the k most likely tokens. Top-p (nucleus sampling) keeps the smallest set of
tokens whose probabilities add up to p. Repetition penalty lowers the scores
of tokens already generated to reduce loops. See
`llm/inference/generation.py`.

## LoRA fine-tuning

Fine-tuning adapts a pretrained model to new behavior. Full fine-tuning
updates every weight, which needs a lot of memory. LoRA (Low-Rank Adaptation)
freezes the original weights and learns a small low-rank update for selected
layers: two thin matrices A and B whose product is added to the frozen weight.
With rank 8 on the attention query and value projections, LoRA trains well
under 1% of SmolLM2's 135M parameters, and the saved adapter is only a few
megabytes. In NEXUS, LoRA fine-tuning runs through the Hugging Face PEFT
library in `fine_tuning/training/pipeline.py`, configured by
`configs/fine_tuning.json` (`lora_rank`, `lora_alpha`, `target_modules`), and
is started with `python -m scripts.finetune_llm` or the dashboard's
Fine-tuning lab.

## QLoRA

QLoRA loads the frozen base model in 4-bit precision and trains LoRA adapters
on top, cutting memory use further so larger models fit on small GPUs. It
needs a compatible CUDA setup and the bitsandbytes library; NEXUS checks both
before enabling it with `--use-4bit`.

## BM25 retrieval

BM25 is the standard keyword-ranking formula used by search engines. It scores
a passage higher when it contains the query's terms, gives rare terms more
weight than common ones (inverse document frequency), and normalizes for
passage length. NEXUS splits files into passages (documentation sections,
functions, classes), ranks them with BM25, corrects misspelled query terms,
and prefers documentation for explanations. See `tools/search/bm25.py` and
`tools/search/workspace_search.py`.

## Retrieval-augmented generation (RAG) and hallucination

Language models can hallucinate: produce fluent but false statements, which
is common for small models like SmolLM2-135M. Retrieval-augmented generation
reduces this by first retrieving relevant documents and then answering from
them with citations. The NEXUS agent builds its answer only from sentences
quoted from retrieved passages (extractive answering in
`agents/analyst/extractive.py`), so every statement can be traced to a source.

## Multi-agent workflow (LangGraph)

The agent task is a graph of five specialized steps built with LangGraph:
the planner structures the task, the researcher retrieves passages, the
analyst assembles a cited answer, the document agent writes the report, and
the reviewer checks it, retrying once if needed. File writes require explicit
approval. See `agents/workflows/graph.py`.

## Server-Sent Events (SSE) streaming

Instead of waiting for the full response, the API sends each piece of text as
soon as it is generated over one HTTP response using the Server-Sent Events
format. The dashboard reads the stream and shows words as they arrive, and the
API reports time to first token. See `/api/models/generate/stream` in
`backend/app.py` and `streamGenerate` in `frontend/src/api.ts`.
