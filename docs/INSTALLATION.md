# Windows installation

This project was developed with Python 3.13 on Windows and uses the existing
CUDA-enabled `.venv`. Keep `.venv` and `.venv-1` separate; do not silently
switch interpreters or replace a CUDA PyTorch build with CPU-only PyTorch.

## Python environment

From the project root in PowerShell:

```powershell
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.13 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch, numpy; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'NumPy', numpy.__version__)"
python -m scripts.detect_hardware
```

If PowerShell blocks activation, use the interpreter explicitly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

`requirements.txt` includes the Python API and database packages. PyTorch is
not replaced when the selected CUDA-enabled installation satisfies its version
constraint. The driver version shown by `nvidia-smi` is distinct from the CUDA
version against which the PyTorch wheel was built.

Optional 4-bit QLoRA dependencies:

```powershell
python -m pip install -r requirements-qlora.txt
```

QLoRA is optional; use ordinary LoRA if bitsandbytes or the current CUDA
combination is unsupported.

## Start the API

In a PowerShell terminal from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open the interactive API docs at `http://127.0.0.1:8000/docs`. By default, API
records are stored in `memory/nexus.sqlite3`. Configure `NEXUS_DATABASE_URL`
before startup to use another SQLAlchemy database URL. See
[API_DOCUMENTATION.md](API_DOCUMENTATION.md).

## Start the dashboard

In another terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies local `/api` requests to port 8000.
For a different backend origin, set `VITE_API_BASE_URL`. Build and lint with:

```powershell
npm run build
npm run lint
```

## Run tests

Python:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Frontend:

```powershell
Set-Location frontend
npm run build
npm run lint
```

The fine-tuning integration tests build tiny local random models and do not
download pretrained weights. The default pretrained model is downloaded only
when explicitly approved.
