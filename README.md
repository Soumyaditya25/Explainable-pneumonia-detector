# Explainable Pneumonia Detector

Chest X-ray pneumonia classifier with Grad-CAM explanations:
ResNet-18 baseline vs fine-tuned DenseNet-121 (TorchXRayVision),
FastAPI backend, Next.js upload UI with heatmap overlay.

> Status: Demo-ready implementation across Phases 0–8. Ollama is optional;
> without it, `/report` returns a grounded deterministic template. PostGIS is
> enabled in the single-container Cloud Run deployment.
> **Primary model:** `data/checkpoints/densenet/densenet121_primary.pt`
> (epoch 8, selected on val AUC among epochs with recall ≥ 0.90):
> accuracy 0.936, recall 0.995, ROC-AUC 0.985 — all PRD targets pass. The API
> serves DenseNet-121 by default. Set
> `PNEUMONIA_CHECKPOINT=data/checkpoints/resnet18_baseline.pt` to compare the
> ResNet-18 baseline locally.

## Structure

```
data/            datasets (gitignored) and the versioned primary model checkpoint
  raw/           untouched Kaggle download
  processed/     cleaned + stratified train/val/test split
  checkpoints/   trained .pt weights and metrics JSON
notebooks/       Kaggle notebooks (training pipeline)
src/             Python package: explain (Grad-CAM), api (FastAPI backend)
app/             Next.js frontend (App Router, TS, Tailwind) — Phase 5
tests/           pytest suite (TEST-01..04) + app/e2e Playwright (TEST-05)
```

## Setup (macOS)

```bash
cd <project-folder>
brew install python@3.12
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                # 67 passed locally; optional service tests may skip
```

(Ubuntu: `python3 -m venv .venv` with system Python 3.12 instead.)

The DenseNet primary checkpoint is included for deployment. Training data and
review artifacts remain gitignored. The ResNet baseline can be downloaded from
the Kaggle notebook Output tab into `data/checkpoints/` for comparison.

## Run the backend

```bash
source .venv/bin/activate
uvicorn src.api.main:app --reload
# docs: http://127.0.0.1:8000/docs
```

Endpoints (JSON with **base64 image**, not multipart — PRD 5.1):

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/predict` | `{"image": "<base64 JPEG/PNG>"}` | `{label, confidence, model, latency_ms}` |
| POST | `/explain` | same | + `heatmap_png_base64`, `lung_zone`, `lung_bbox_fraction`, `low_confidence_explanation` |
| POST | `/report` | `{label, confidence, lung_zone}` | grounded report (Ollama or safe template fallback) |
| GET | `/outbreak-map` | – | PostGIS cluster GeoJSON (empty when unavailable) |
| GET | `/health` | – | service + loaded-model info |

Validation: JPEG/PNG, ≤ 10 MB, plausible chest-X-ray dimensions, valid base64 —
otherwise HTTP 400 with a clear message (TEST-04). Models load once at startup
(TR-001). Measured locally: `/predict` ≈ 11 ms, `/explain` ≈ 51 ms (budget 2 s).

## Run the frontend (Phase 5)

```bash
cd app
npm install
npm run dev            # http://localhost:3000
```

Requires the backend running (above). The UI uploads a JPEG/PNG (≤ 10 MB),
POSTs it as base64 to `/explain`, and renders label + confidence + latency +
the Grad-CAM overlay with an opacity slider + disclaimer. Set
`NEXT_PUBLIC_API_MODE=mock` in `app/.env.local` to run without the backend.

**TEST-05 (E2E, real Chrome):** with both servers running,

```bash
cd app && npx playwright test    # 1 passed — UI round trip ≈ 320–630 ms (< 2 s budget)
```

The spec (`app/e2e/test05.spec.ts`) uploads `app/e2e/fixtures/sample_chest_xray.png`,
asserts label/confidence/heatmap/slider/disclaimer render, verifies the slider
hides the overlay at 0%, checks the < 2 s budget, and saves a screenshot to
`app/e2e/artifacts/test05-result.png`.

## Deployment

The existing single-container Dockerfile can be deployed to Cloud Run by
manually dispatching [`deploy-cloud-run.yml`](.github/workflows/deploy-cloud-run.yml).
Automatic deployment on code pushes is currently paused. See
[`DEPLOYMENT.md`](DEPLOYMENT.md) for one-time GCP setup, secure GitHub OIDC
authentication, cost controls, and required repository variables. The map is
seeded with synthetic demo records; do not treat them as real surveillance
data. Cloud Run's local PostGIS storage is ephemeral, so logged predictions do
not survive instance scale-down.

## License / attribution

- Dataset: Kaggle "Chest X-Ray Images (Pneumonia)" — for educational use.
- Pretrained weights: torchxrayvision (Apache-2.0). Not a medical device.
