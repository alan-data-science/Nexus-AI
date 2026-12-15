# Troubleshooting

## CUDA reports unavailable

Confirm the selected interpreter and PyTorch build:

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m scripts.detect_hardware
```

Use `.venv`, not the CPU-only `.venv-1`. The NVIDIA driver version and
`torch.version.cuda` are separate values. CPU training/inference remains
available when CUDA cannot be initialized.

## API reports a missing checkpoint or adapter

Train the scratch GPT with `python -m scripts.train_gpt` before selecting
`configs/model.json` in agent analysis or model inference. A fine-tuned model
requires both its locally cached base model and saved adapter. The API does not
download them during inference.

Fine-tuning model download is disabled by default. To permit it, explicitly
select the download-consent option in the dashboard or send
`allow_model_download: true` to the fine-tuning endpoint.

## QLoRA or bitsandbytes does not load

QLoRA requires CUDA, a compatible bitsandbytes wheel, and sufficient available
VRAM. Install the optional dependency with
`python -m pip install -r requirements-qlora.txt`. If the import or resource
check fails, turn off 4-bit mode and use LoRA, reduce sequence/batch sizes, or
choose a smaller base model. The pipeline does not silently switch modes.

## Out-of-memory errors

Reduce the GPT batch size, context length, or layer/width settings. For
fine-tuning, reduce `max_seq_len`, batch size, or use QLoRA only when the
hardware/runtime check permits it. Close other GPU applications and verify
available RAM/VRAM with `python -m scripts.detect_hardware`.

## Dashboard says API offline

Start the backend from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The dashboard's Vite proxy expects port 8000. If the API uses another origin,
set `VITE_API_BASE_URL` and restart Vite. Verify `http://127.0.0.1:8000/api/health`.

## Agent report cannot be saved

The planner only requests a save when the task asks to save/write/export. The
workflow holds writes unless the explicit `--approve-write` flag or API
`approve_write: true` is supplied. Approved files are restricted to
`docs/generated/` beneath the configured workspace.

## Tests or frontend commands fail

Run Python tests with the selected environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run frontend commands from the correct directory:

```powershell
Set-Location frontend
npm ci
npm run build
npm run lint
```

If the frontend reports no build script, check that PowerShell's current
directory is `frontend`; the root project is Python-based.
