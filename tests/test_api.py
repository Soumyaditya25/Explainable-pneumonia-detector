"""TEST-03 and TEST-04 for the FastAPI backend (PRD section 8.1).

TEST-03: POST /predict contract — 200 with {label, confidence}.
TEST-04: corrupt / non-image / oversized / implausible file -> 400 with a
         clear error message.

Uses FastAPI's TestClient against the real ResNet checkpoint in
data/checkpoints/ (skipped if it has not been downloaded yet). The whole
suite shares one app lifespan, so the model is loaded exactly once.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app

CKPT = "data/checkpoints/resnet18_baseline.pt"


# ---------- helpers ----------

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _png_bytes(w: int = 512, h: int = 512) -> bytes:
    """A plausible chest-X-ray-shaped PNG: smooth gradient + noise, grayscale."""
    rng = np.random.RandomState(0)
    base = np.linspace(0.15, 0.85, h, dtype=np.float32)[:, None]
    base = np.repeat(base, w, axis=1)
    arr = np.clip(base + rng.rand(h, w).astype(np.float32) * 0.08, 0.0, 1.0)
    im = Image.fromarray((arr * 255).astype(np.uint8), mode="L").convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(w: int = 512, h: int = 512) -> bytes:
    rng = np.random.RandomState(1)
    im = Image.fromarray(rng.randint(0, 255, (h, w), dtype=np.uint8), mode="L")
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    import os
    from pathlib import Path

    if not Path(CKPT).exists():
        pytest.skip("baseline checkpoint not downloaded yet")
    os.environ.setdefault("PNEUMONIA_CHECKPOINT", CKPT)
    with TestClient(app) as c:
        yield c


# ---------- happy path ----------

def test_health_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["classes"] == ["NORMAL", "PNEUMONIA"]


def test_test03_predict_contract(client):
    """TEST-03: 200 + {label, confidence} for a valid image."""
    r = client.post("/predict", json={"image": _b64(_png_bytes())})
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"label", "confidence"}.issubset(body)
    assert body["label"] in ("NORMAL", "PNEUMONIA")
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_accepts_jpeg(client):
    r = client.post("/predict", json={"image": _b64(_jpeg_bytes())})
    assert r.status_code == 200, r.text
    assert r.json()["label"] in ("NORMAL", "PNEUMONIA")


def test_predict_accepts_data_url(client):
    payload = "data:image/png;base64," + _b64(_png_bytes())
    r = client.post("/predict", json={"image": payload})
    assert r.status_code == 200, r.text


def test_test04_explain_contract(client):
    """Explain returns a decodable heatmap PNG + lung-zone fields."""
    r = client.post("/explain", json={"image": _b64(_png_bytes())})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in ("NORMAL", "PNEUMONIA")
    heatmap = base64.b64decode(body["heatmap_png_base64"])
    with Image.open(io.BytesIO(heatmap)) as im:
        assert im.format == "PNG"
        assert im.size == (224, 224)
    zone = body["lung_zone"]
    assert zone["laterality"] in ("left", "right", "bilateral")
    assert zone["vertical_zone"] in ("upper", "middle", "lower")
    assert 0.0 <= body["lung_bbox_fraction"] <= 1.0
    assert isinstance(body["low_confidence_explanation"], bool)


# ---------- CORS (Phase 5: Next.js browser client) ----------


def test_cors_preflight_allows_next_dev(client):
    """The Next.js dev server (:3000) must be able to preflight POST /predict."""
    r = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_header_on_actual_response(client):
    """Browser responses carry the allow-origin header (not just preflights)."""
    r = client.post(
        "/predict",
        json={"image": _b64(_png_bytes())},
        headers={"Origin": "http://localhost:3000"},
    )
    assert r.status_code == 200, r.text
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_rejects_unknown_origin(client):
    r = client.options(
        "/predict",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    # middleware answers preflights for allowed origins only; others get no header
    assert r.headers.get("access-control-allow-origin") != "http://evil.example"


def test_report_contract(client):
    """Phase 6: /report returns a grounded report (LLM when up, template else)."""
    r = client.post(
        "/report",
        json={"label": "PNEUMONIA", "confidence": 0.97,
              "lung_zone": {"centroid": [0.4, 0.6], "laterality": "right",
                            "vertical_zone": "lower", "label": "right lower lung zone"}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body["report"], str) and body["report"]
    assert "pneumonia" in body["report"].lower()  # LLM may vary case
    assert "right lower lung zone" in body["report"]
    # stub=True only on template fallback (LLM down or filtered output)
    if not body["stub"]:
        assert body["model"], "LLM-backed reports must name their model"


def test_report_normal_has_no_disease_language(client):
    """Sanity check toward TEST-08: the NORMAL stub never asserts disease."""
    r = client.post("/report", json={"label": "NORMAL", "confidence": 0.99})
    assert r.status_code == 200
    text = r.json()["report"].lower()
    assert "pneumonia" not in text  # never disease-positive for a NORMAL label


def test_outbreak_map_stub_is_geojson(client):
    """GeoJSON contract holds with or without PostGIS (empty when DB down)."""
    r = client.get("/outbreak-map")
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "FeatureCollection"
    assert isinstance(body["features"], list)


# ---------- TEST-04: rejection paths ----------

def test_test04_corrupt_file_400(client):
    """Not-an-image bytes -> 400 with a clear message."""
    r = client.post("/predict", json={"image": _b64(b"this is definitely not an image")})
    assert r.status_code == 400, r.text
    assert "not a JPEG or PNG" in r.json()["detail"]


def test_test04_invalid_base64_400(client):
    r = client.post("/predict", json={"image": "!!!definitely-not-base64!!!"})
    assert r.status_code == 400
    assert "base64" in r.json()["detail"].lower()


def test_test04_truncated_jpeg_400(client):
    """Valid JPEG magic but corrupt body -> 400 (verify() catches it)."""
    r = client.post("/predict", json={"image": _b64(b"\xff\xd8\xff\xe0" + b"garbage" * 50)})
    assert r.status_code == 400
    assert "decoded" in r.json()["detail"]


def test_test04_oversized_400(client):
    """PRD 5.1: > 10 MB -> 400."""
    blob = b"\x89PNG\r\n\x1a\n" + b"\x00" * (11 * 1024 * 1024)
    r = client.post("/predict", json={"image": _b64(blob)})
    assert r.status_code == 400
    assert "10 MB" in r.json()["detail"]


def test_test04_implausible_dimensions_400(client):
    """Tiny non-X-ray image -> 400 with a dimensions message."""
    r = client.post("/predict", json={"image": _b64(_png_bytes(10, 10))})
    assert r.status_code == 400
    assert "dimensions" in r.json()["detail"]


def test_missing_image_field_422(client):
    """Pydantic contract: missing/blank 'image' is a schema error (422)."""
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"image": ""}).status_code in (400, 422)


def test_latency_budget_reported(client):
    """Informational: /predict reports server-side latency (PRD < 2 s target)."""
    r = client.post("/predict", json={"image": _b64(_png_bytes())})
    assert r.status_code == 200
    latency = r.json()["latency_ms"]
    print(f"\n/predict latency: {latency} ms (budget {2000} ms)")
    assert latency < 10000  # hard sanity cap only; PRD's 2 s is checked on target hardware
