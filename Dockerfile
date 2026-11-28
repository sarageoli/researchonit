# ResearchOnIt: web UI + API (+ CLI) in one image. CPU-only PyTorch for Docling.
#   docker compose up -d --build      → http://127.0.0.1:8000
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/home/app/.cache/huggingface

# Libraries Docling's PDF / image stack loads at run time; curl for the health check.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (cached layer), then the code.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Unprivileged user; the folders below are volumes in compose.yaml.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p data output vector_db logs bib/articles /papers /home/app/.cache \
 && chown -R app:app /app /papers /home/app/.cache
USER app

ENV WEB_UI_HOST=0.0.0.0 \
    WEB_UI_PORT=8000 \
    KB_IN_CONTAINER=1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -s -o /dev/null http://127.0.0.1:8000/health || exit 1

CMD ["kb", "serve"]
