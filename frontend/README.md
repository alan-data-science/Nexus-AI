# NEXUS AI dashboard

The React/Vite/TypeScript dashboard connects to the local FastAPI service. From
the project root, run the API in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to
`http://127.0.0.1:8000`; set `VITE_API_BASE_URL` when using a different API
origin. The dashboard supports task submission and progress polling, agent
status/history, GPT training, LoRA/QLoRA jobs, local generation, model catalog,
and text-document storage/search.

Validate production assets and lint:

```powershell
npm run build
npm run lint
```

The dashboard uses local service endpoints only. It does not include an
external-model client or transmit prompts to a provider. Fine-tuning downloads
still require explicit approval in the dashboard.
