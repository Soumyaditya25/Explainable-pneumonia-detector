"""Explainable Pneumonia Detector — FastAPI backend (Phase 4, PRD section 5.1).

Endpoints
--------
POST /predict        JSON {image: base64} -> {label, confidence, ...}   (TEST-03)
POST /explain        same input -> + Grad-CAM heatmap + lung-zone fields
POST /report         structured findings -> report text (Phase 6 stub)
GET  /outbreak-map   PostGIS cluster GeoJSON (Phase 7 stub)
GET  /health         liveness + loaded-model info

Invalid images (not JPEG/PNG, > 10 MB, implausible dimensions, bad base64)
-> HTTP 400 with a clear message (TEST-04).

Run locally:
    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from src.api.model_loader import DEFAULT_CHECKPOINT, load_checkpoint
from src.api.preprocess import (
    InvalidImage,
    build_preprocess,
    decode_and_validate,
    preprocess_image,
)
from src.api.schemas import (
    ExplainResponse,
    ImageRequest,
    PredictResponse,
    ReportRequest,
    ReportResponse,
)
from src.explain.gradcam import explain_prediction, make_overlay

logger = logging.getLogger("pneumonia.api")

# PRD TR-001 latency budget: < 2 s per image on CPU including Grad-CAM.
LATENCY_BUDGET_MS = 2000.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE at startup (TR-001) — never per request."""
    ckpt = os.environ.get("PNEUMONIA_CHECKPOINT", str(DEFAULT_CHECKPOINT))
    device = os.environ.get("PNEUMONIA_DEVICE", "cpu")
    model, meta = load_checkpoint(ckpt)
    app.state.model = model.to(device).eval()
    app.state.meta = meta
    app.state.device = device
    app.state.preprocess = build_preprocess(meta["architecture"])
    logger.info(
        "loaded %s (arch=%s, classes=%s, device=%s)",
        meta["checkpoint"], meta["architecture"], meta["classes"], device,
    )
    # Phase 7: create/seed PostGIS schema when DATABASE_URL is set (no-op else)
    try:
        from src.api import geo

        geo.init_db()
        if geo.dsn():
            logger.info("PostGIS ready: %d clinics", len(geo.clinics_geojson()["features"]))
    except Exception as exc:  # DB must never block model serving
        logger.warning("PostGIS init skipped: %s", exc)
    yield


app = FastAPI(
    title="Explainable Pneumonia Detector API",
    version="0.1.0",
    description="CNN prediction + Grad-CAM explanation + report + outbreak map (PRD v2.0)",
    lifespan=lifespan,
)

# Phase 5: the Next.js app runs on :3000 and calls this API from the browser.
# Origins are env-overridable (CORS_ORIGINS=...) for deployment (Phase 8).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.environ.get(
            "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if o.strip()
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(InvalidImage)
async def invalid_image_handler(request: Request, exc: InvalidImage) -> JSONResponse:
    """TEST-04: every validation failure surfaces as 400 with a clear message."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _predict_tensor(req: ImageRequest) -> tuple[torch.Tensor, object]:
    """Shared intake for /predict and /explain: validate + preprocess."""
    im = decode_and_validate(req.image)  # raises InvalidImage -> 400
    x = preprocess_image(im, app.state.meta["architecture"], app.state.preprocess)
    return x.to(app.state.device), im


def _forward(x: torch.Tensor) -> tuple[str, float]:
    model = app.state.model
    classes = app.state.meta["classes"]
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    idx = int(probs.argmax())
    return classes[idx], float(probs[idx])


def _check_latency(elapsed_ms: float) -> None:
    if elapsed_ms > LATENCY_BUDGET_MS:
        logger.warning(
            "latency %.0f ms exceeds PRD budget of %.0f ms", elapsed_ms, LATENCY_BUDGET_MS
        )


@app.get("/health")
def health() -> dict:
    meta = app.state.meta
    from src.api import geo
    from src.explain.report import LLM_MODEL, llm_available

    return {
        "status": "ok",
        "model": meta["checkpoint"],
        "architecture": meta["architecture"],
        "classes": meta["classes"],
        "device": app.state.device,
        "llm": {"model": LLM_MODEL, "available": llm_available()},
        "postgis": geo.available(),
    }


def _log_prediction(req: ImageRequest, label: str, confidence: float,
                    latency_ms: float) -> int | None:
    """Optional PostGIS logging + region cluster count (Feature 5 fusion layer)."""
    if req.clinic_id is None:
        return None
    from src.api import geo

    geo.record_prediction(label, confidence, latency_ms, req.clinic_id)
    if label != "PNEUMONIA":
        return None  # clustering covers pneumonia-positive cases only
    return geo.cluster_cases_for_clinic(req.clinic_id)


@app.post("/predict", response_model=PredictResponse)
def predict(req: ImageRequest) -> PredictResponse:
    """Image -> {label, confidence} (PRD 5.1, TEST-03)."""
    t0 = time.perf_counter()
    x, _ = _predict_tensor(req)
    label, confidence = _forward(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    _check_latency(elapsed_ms)
    cluster_cases = _log_prediction(req, label, confidence, elapsed_ms)
    return PredictResponse(
        label=label,
        confidence=round(confidence, 4),
        model=app.state.meta["checkpoint"],
        latency_ms=round(elapsed_ms, 1),
        cluster_cases=cluster_cases,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(req: ImageRequest) -> ExplainResponse:
    """Image -> prediction + Grad-CAM heatmap (base64 PNG) + lung-zone fields."""
    t0 = time.perf_counter()
    x, _ = _predict_tensor(req)
    meta = app.state.meta
    out = explain_prediction(app.state.model, x, meta["architecture"])

    overlay = make_overlay(x, out["cam"], meta["architecture"])  # uint8 RGB
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    heatmap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    _check_latency(elapsed_ms)
    cluster_cases = _log_prediction(
        req, meta["classes"][out["predicted_class"]], out["confidence"], elapsed_ms
    )
    return ExplainResponse(
        label=meta["classes"][out["predicted_class"]],
        confidence=round(out["confidence"], 4),
        model=meta["checkpoint"],
        latency_ms=round(elapsed_ms, 1),
        heatmap_png_base64=heatmap_b64,
        lung_zone=out["lung_zone"],
        lung_bbox_fraction=out["lung_bbox_fraction"],
        low_confidence_explanation=out["low_confidence_explanation"],
        cluster_cases=cluster_cases,
    )


@app.post("/report", response_model=ReportResponse)
def report(req: ReportRequest) -> ReportResponse:
    """Structured findings -> grounded LLM report (Feature 4, PRD 5.1).

    The local instruction-tuned LLM (phi3.5 via Ollama) rephrases ONLY the
    structured fields. Its draft passes the TEST-08 keyword filter (no
    disease-positive language when label is NORMAL); unsafe drafts get one
    retry, then the deterministic safe template. Falls back to the template
    directly when Ollama is unreachable. Excluded from the 2s latency budget
    per PRD section 2.3.
    """
    if req.label not in app.state.meta["classes"]:
        raise HTTPException(
            status_code=422, detail=f"label must be one of {app.state.meta['classes']}"
        )
    from src.explain.report import generate_report  # deferred: keeps startup light

    out = generate_report(
        label=req.label,
        confidence=req.confidence,
        zone_label=req.lung_zone.label if req.lung_zone else None,
    )
    return ReportResponse(**out)


@app.get("/clinics")
def clinics() -> dict:
    """Geocoded CLINICS list for the frontend clinic selector (US-03)."""
    from src.api import geo

    return geo.clinics_geojson()


@app.get("/outbreak-map")
def outbreak_map() -> dict:
    """ST_ClusterDBSCAN outbreak clusters as GeoJSON (Feature 5, TEST-07).

    Recent pneumonia-positive cases geocoded to their reporting clinic are
    clustered (eps=75 m, minpoints=3); clusters below the k-anonymity
    threshold (5 cases) are suppressed and only counted in properties.
    Without DATABASE_URL returns an empty FeatureCollection (frontend-safe).
    """
    from src.api import geo

    return geo.outbreak_geojson()
