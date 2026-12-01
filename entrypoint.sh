#!/bin/bash
# Single-container entrypoint for the HF Space:
#   1. PostGIS (image entrypoint inits the cluster on first boot)
#   2. FastAPI on 127.0.0.1:8000 (model loads in its lifespan)
#   3. Next.js on 0.0.0.0:7860 — the only port HF forwards; its rewrites
#      proxy /explain, /report, /clinics, /outbreak-map, /health to :8000.
set -e

cd /srv/app

echo "[space] starting PostGIS..."
docker-entrypoint.sh postgres &
until pg_isready -q -h 127.0.0.1 -U "$POSTGRES_USER"; do
    sleep 1
done
echo "[space] PostGIS ready."

echo "[space] starting FastAPI on 127.0.0.1:8000..."
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
n=0
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
    sleep 1
    n=$((n + 1))
    if [ "$n" -gt 90 ]; then
        echo "[space] backend failed to become healthy in 90s" >&2
        exit 1
    fi
done
echo "[space] API ready."

echo "[space] starting Next.js on 0.0.0.0:7860..."
cd /srv/app/app
exec npx next start -p 7860 -H 0.0.0.0
