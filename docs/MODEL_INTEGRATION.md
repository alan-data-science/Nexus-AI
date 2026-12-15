# NEXUS model integration

The shared interface in `llm/model_interface.py` supports the educational
scratch NEXUS GPT, a local pretrained Hugging Face causal LM, a local
Hugging Face model plus PEFT adapter, and an explicitly injected external
provider. Each backend reports its provider, model type, and identity.
Inference and agent execution never download a model automatically.

## Pretrained chat and agent analysis

The default `configs/model.json` selects
`HuggingFaceTB/SmolLM2-135M-Instruct` through
`configs/fine_tuning.json`. Cache this model before use with the approved
download workflow; API inference only loads local files. The frontend's Model
chat sends the recent conversation (up to 15 messages) to the pretrained
model's chat template. This context is kept only in the current browser
session. Model chat does not call workspace tools.

To explicitly download the configured base model from the command line, run
the agent task runner with `--allow-model-download`:

```powershell
python -m scripts.run_agent_task "Explain artificial intelligence" --model-config configs/model.json --allow-model-download
```

Agent tasks remain a separate mode. When enabled, the configured model adds
unverified supplemental analysis to the analyst stage; planning, research,
document drafting, review, workspace restrictions, and write approval remain
the responsibility of the existing workflow.

The small 135M model is a limited local assistant, not a commercial-model
replacement. Its answers may be incomplete or incorrect.

## Use the custom GPT with the analyst

Train or provide a compatible checkpoint, then run:

```powershell
python -m scripts.run_agent_task "Analyze evidence about causal attention" --model-config configs/model.json
```

To use the scratch GPT with the analyst, set `provider` to `custom_gpt` and
select its local checkpoint in `configs/model.json`. The analyst receives only
the task and local research excerpts; its generated text is labeled as
supplemental and unverified in the final report. The tiny GPT checkpoint is an
educational model and may produce incoherent text.

To select an already-trained LoRA adapter, edit the model configuration:

```json
{
  "provider": "fine_tuned",
  "fine_tuning_config_path": "configs/fine_tuning.json",
  "adapter_path": "fine_tuning/adapters/smollm2-nexus-lora",
  "max_new_tokens": 80,
  "temperature": 0.8,
  "top_k": 40
}
```

The base model and adapter must be available locally. Loading is offline by
default. `--allow-model-download` explicitly permits Hugging Face downloads;
do not use it unless you intend to fetch the configured base model.

## External providers

External models use the same `TextGenerationModel` interface, but the project
does not ship a network client or API key. Python integrations can pass an
explicit callable adapter to `load_text_model`; the callable receives the
prompt and generation settings. No outbound requests happen unless that
adapter chooses to make them.

## Default behavior and limitations

Without `--model-config` in the command-line task runner, the deterministic
local workflow remains active and does not invoke a language model. API agent
tasks use the configured model when requested in the UI. Model output is
supplementary rather than authoritative: sourced observations remain separate,
and the report identifies the model output and its verification limitation.
This is not a claim that the educational GPT matches a general-purpose
assistant.
