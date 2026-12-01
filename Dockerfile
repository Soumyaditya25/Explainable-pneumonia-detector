# syntax=docker/dockerfile:1
# Single-container image for the Hugging Face Space (PRD section 9):
# PostGIS + FastAPI (CNN + Grad-CAM + grounded report) + Next.js UI, all
# behind ONE exposed port (7860 — HF only forwards app_port).
#
# Local check:  docker build -t pneumonia-space . && docker run -p 7860:7860 pneumonia-space
# Compose stack uses Dockerfile.backend / Dockerfile.frontend instead.
FROM postgis/postgis:16-3.4

# Node 22 (Next.js 16 requires >= 20) + curl for health waits.
# The base image's apt sources are stale: pgdg.list 404s (PostGIS is already
# installed, we don't need it) and bullseye-security moved to the archive.
RUN rm -f /etc/apt/sources.list.d/pgdg.list \
    && sed -i '/debian-security/d' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Python 3.12 via uv (bookworm only ships 3.11).
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv
ENV UV_PYTHON=3.12 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

WORKDIR /srv/app

# CPU-only torch first (skips the ~2.5 GB CUDA wheels), then the rest.
# --no-cache keeps uv's download cache out of the image layer (~1.5 GB).
# /root/.local/share/uv must STAY: it holds the uv-managed CPython that
# .venv/bin/python symlinks to (deleting it breaks every entry point).
COPY requirements.txt .
RUN uv venv --python 3.12 .venv \
    && uv pip install --no-cache --python .venv/bin/python torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --no-cache --python .venv/bin/python -r requirements.txt \
    && rm -rf /root/.cache

COPY src/ src/
COPY data/checkpoints/ data/checkpoints/

# Frontend in "proxy" mode: the client calls same-origin relative paths and
# next.config.ts rewrites forward them to the in-container API. ENV must be
# set BEFORE `next build` — both values are baked in at build time.
COPY app/ app/
ENV NEXT_PUBLIC_API_MODE=proxy \
    API_PROXY_TARGET=http://127.0.0.1:8000 \
    NEXT_TELEMETRY_DISABLED=1
RUN cd app && npm ci && npm run build

# PostGIS cluster (image entrypoint creates role+db from these) and the API URL.
ENV POSTGRES_USER=pneumonia \
    POSTGRES_PASSWORD=pneumonia \
    POSTGRES_DB=pneumonia \
    DATABASE_URL=postgresql://pneumonia:pneumonia@127.0.0.1:5432/pneumonia \
    PYTHONUNBUFFERED=1

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 7860
# /health is served by Next via the same-origin rewrite -> proves the whole
# chain (HF -> Next -> FastAPI -> PostGIS) is alive.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -sf http://127.0.0.1:7860/health || exit 1

CMD ["/entrypoint.sh"]
