# Deployment and security boundaries

NEXUS AI currently supports **local development**, not a hardened public
deployment. The API has no authentication, and agent file tools are scoped to
the configured workspace but should still be treated as privileged. Do not
bind the API to a public interface or expose it through a public reverse proxy.
The API also rejects unapproved Host headers and browser Origin headers, and
adds no-cache and basic content-protection response headers. These checks help
keep the documented local setup local; they are not authentication and do not
protect against other software already running as your Windows user.

## Run locally on Windows

From the project root, start the API in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal, start the dashboard:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite forwards `/api` requests to the local API.
For environment creation and verification, see [INSTALLATION.md](INSTALLATION.md).

For one-click startup, double-click `Start NEXUS AI.bat` in the project root.
It reuses the existing `.venv` and `frontend/node_modules`, starts only services
that are not already responding, waits for local readiness, and opens the
dashboard. It does not install dependencies or download models. To stop the
services, close their minimized console windows. Clicking a folder itself only
opens it in File Explorer; launch the `.bat` file inside the folder.

## Before remote or production use

These are not implemented or validated as production features:

- User authentication, authorization, and per-user task/data isolation.
- Production CORS, TLS, secret management, and request-rate limits.
- Database migrations, backups, and a live PostgreSQL deployment test.
- A production frontend server, container images, and GPU-enabled Docker
  configuration.
- Multi-worker coordination for queued jobs. The current background worker is
  intended for a single local API process.

Do not treat the SQLite development database or the local job queue as a
production persistence and scheduling solution. Do not put credentials in
source files or expose model-download controls to untrusted users. A production
deployment requires these controls to be designed, implemented, and tested
before network exposure.

## Local privacy and recovery

The local database, task history, generated reports, checkpoints, and adapters
may contain personal information. Restrict access to the Windows account that
runs NEXUS and use full-disk encryption where available. To make a manual
backup, stop the API cleanly first, then copy `memory/nexus.sqlite3`,
`memory/task_history.sqlite3`, `docs/generated/`, `llm/checkpoints/`, and
`fine_tuning/adapters/` to a protected offline location. Backups are not
encrypted by NEXUS; protect them accordingly. Test recovery by restoring into
a separate copy of the project, never over the working data.
