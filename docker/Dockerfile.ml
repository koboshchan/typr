# syntax=docker/dockerfile:1.7
# Multistage builder/runner Dockerfile for TyprNet v4 internal Python ML server.
# Runs on CUDA when an NVIDIA GPU is attached (via docker-compose.gpu.yml),
# and falls back cleanly to CPU when no CUDA device is present.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Create isolated virtualenv and install CUDA-capable PyTorch (on amd64) + project deps.
# Falls back cleanly to standard CPU PyTorch wheels on arm64 / CPU-only hosts.
COPY pyproject.toml ./
RUN uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python \
      --index-strategy unsafe-best-match \
      --index-url https://download.pytorch.org/whl/cu124 \
      --extra-index-url https://pypi.org/simple \
      "torch>=2.4.0" && \
    uv pip install --python /app/.venv/bin/python \
      "pyarrow>=17.0.0" \
      "tokenizers>=0.20.0" \
      "numpy>=1.26.0" \
      "transformers>=4.49.0" \
      "peft>=0.14.0" \
      "safetensors>=0.4.5" \
      "huggingface-hub>=0.26.0" \
      "tqdm>=4.66.0" \
      "fastapi>=0.115.0" \
      "uvicorn>=0.32.0"

COPY typr ./typr
RUN uv pip install --python /app/.venv/bin/python --no-deps .

# ---------------------------------------------------------------------------
# Minimal runtime stage (no uv, compilers, or pip caches)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runner

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME="/cache/huggingface" \
    TYPR_DEVICE="auto" \
    IDLE_TIMEOUT_SEC="300" \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 curl && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system --gid 1001 typr && \
    useradd --system --uid 1001 --gid typr --create-home typr && \
    mkdir -p /app /cache/huggingface && \
    chown -R typr:typr /app /cache

WORKDIR /app

COPY --from=builder --chown=typr:typr /app/.venv /app/.venv
COPY --from=builder --chown=typr:typr /app/typr /app/typr

USER typr

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["python", "-m", "typr.server", "--host", "0.0.0.0", "--port", "8000"]
