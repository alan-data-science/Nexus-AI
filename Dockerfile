# NEXUS AI API (CPU build). GPU users: start from an NVIDIA CUDA PyTorch image instead.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY agents agents
COPY backend backend
COPY configs configs
COPY database database
COPY datasets datasets
COPY docs docs
COPY fine_tuning fine_tuning
COPY llm llm
COPY scripts scripts
COPY tools tools

RUN useradd --create-home nexus && mkdir -p memory llm/checkpoints fine_tuning/adapters \
 && chown -R nexus /app
USER nexus

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
