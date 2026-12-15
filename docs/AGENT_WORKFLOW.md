# NEXUS local agent workflow

Milestone 4 adds a real LangGraph graph with distinct planner, researcher,
analyst, document, and quality-review nodes. Pydantic schemas define plans,
findings, analysis, and review results. Each execution records ordered events in
`memory/task_history.sqlite3`.

## What this workflow currently does

- The planner turns a request into an ordered, structured task plan.
- The researcher searches only approved text files inside the selected
  workspace and preserves relative-path/line references.
- The analyst summarizes retrieved excerpts and reports explicit limitations.
- The document agent drafts Markdown with citations.
- The reviewer checks document structure and can route one correction cycle
  through the analyst/document stages.
- A requested file write is held until explicit approval. Approved reports are
  restricted to `docs/generated/` beneath the selected workspace.

Planning, research, and review remain deterministic. The analyst can optionally
use the configured model for supplemental analysis; this does not replace
source-attributed observations. The API dashboard enables the configured model
for agent tasks by default, while the command-line runner requires an explicit
model configuration. The current default model configuration selects local
SmolLM2-135M-Instruct, not the educational scratch GPT. Model output remains
clearly labeled unverified.
Approved external web search remains future work.
Search currently reads local workspace content only; it performs no network
requests or arbitrary shell commands. If a task names a supported workspace
relative path (for example `docs/notes.md`), research is focused on that file;
the same workspace path checks still prevent traversal outside the workspace.

To enable model-generated supplemental analysis, supply a model configuration:

```powershell
python -m scripts.run_agent_task "Analyze evidence about causal attention" --model-config configs/model.json
```

The model may be the local pretrained SmolLM2 model, the custom-GPT checkpoint,
or an already-downloaded fine-tuned adapter. Downloads are disabled unless
`--allow-model-download` is explicitly supplied. See
[MODEL_INTEGRATION.md](MODEL_INTEGRATION.md) for backend configuration and
external-provider integration.

## Run a task

From the project root with `.venv` active:

```powershell
python -m scripts.run_agent_task "Summarize evidence about causal attention"
```

Ask the workflow to save a report; it returns a draft and does not write until
you explicitly approve:

```powershell
python -m scripts.run_agent_task "Research causal attention and save a report"
python -m scripts.run_agent_task "Research causal attention and save a report" --approve-write
```

The second command saves under the selected workspace's `docs/generated/`
folder. Use `--workspace` to scope local file reading/writing and `--history-db`
to select a local SQLite history file. The default history database is ignored
by Git.

## Limitations

Web search, model-backed planning, shared long-term conversational memory, MCP
servers, and API-based approval prompts are not part of this milestone. The
human approval switch is currently an explicit command-line/workflow argument;
the upcoming API will need to expose it as an approval step rather than silently
granting it.
