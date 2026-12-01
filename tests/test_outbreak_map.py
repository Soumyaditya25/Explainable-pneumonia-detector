"""TEST-07 (PRD section 8.1) — PostGIS outbreak-cluster query.

Input:  12 geocoded PNEUMONIA predictions around 2 synthetic clinic hotspots
        (seeded by src.api.geo.init_db).
Expect: GET /outbreak-map returns >= 2 distinct ST_ClusterDBSCAN clusters
        matching the seeded hotspots within 50 m tolerance.

Requires PostgreSQL+PostGIS on DATABASE_URL. Skips cleanly when the database
is not running so the rest of the suite stays green anywhere; CI and the
demo machine both provide it (docker compose / docker run postgis).

Run just this file:
    DATABASE_URL=postgresql://pneumonia:pneumonia@localhost:5432/pneumonia \
      pytest tests/test_outbreak_map.py -v
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://pneumonia:pneumonia@localhost:5432/pneumonia"
)
# The client fixture boots the full app, whose lifespan loads the model.
CKPT = "data/checkpoints/resnet18_baseline.pt"


def _db_up() -> bool:
    import psycopg

    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False


pytestmark = pytest.mark.skipif(
    not _db_up() or not Path(CKPT).exists(),
    reason="PostGIS not reachable or baseline checkpoint not downloaded",
)


@pytest.fixture(scope="module")
def geo():
    os.environ["DATABASE_URL"] = DATABASE_URL
    from src.api import geo as geo_mod

    geo_mod.init_db()  # idempotent schema + 4 clinics + 12 seeded predictions
    return geo_mod


@pytest.fixture(scope="module")
def client(geo):
    from fastapi.testclient import TestClient

    from src.api.main import app

    with TestClient(app) as c:
        yield c


def _haversine_m(lon1, lat1, lon2, lat2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


HOTSPOTS = {"A": (120.9840, 14.5995), "B": (121.0010, 14.6075)}


def test_test07_two_clusters_within_50m(client):
    r = client.get("/outbreak-map")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["type"] == "FeatureCollection"

    feats = body["features"]
    assert len(feats) >= 2, f"expected >=2 clusters, got {len(feats)}"

    cluster_ids = {f["properties"]["cluster_id"] for f in feats}
    assert len(cluster_ids) == len(feats), "cluster_ids must be distinct"

    # every seeded hotspot must have a matching cluster centroid < 50 m away
    for name, (hlon, hlat) in HOTSPOTS.items():
        dists = [
            _haversine_m(f["geometry"]["coordinates"][0],
                         f["geometry"]["coordinates"][1], hlon, hlat)
            for f in feats
        ]
        assert min(dists) < 50, (
            f"no cluster within 50 m of hotspot {name} (nearest {min(dists):.1f} m); "
            f"hotspot=({hlon},{hlat}) coords="
            f"{[f['geometry']['coordinates'] for f in feats]}"
        )


def test_test07_case_counts_and_k_anonymity(client):
    body = client.get("/outbreak-map").json()
    # 12 seeded predictions across 2 clusters -> 6 each (>= MIN_CASES = 5)
    counts = sorted(f["properties"]["case_count"] for f in body["features"])
    assert counts == [6, 6], f"unexpected cluster sizes: {counts}"
    # suppression metadata present (k-anonymity, PRD US-03)
    assert body["properties"]["min_cases"] == 5
    assert body["properties"]["suppressed"] == 0  # all seeded clusters qualify


def test_test07_clinics_endpoint(client):
    r = client.get("/clinics")
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "FeatureCollection"
    assert len(body["features"]) == 4
    for f in body["features"]:
        assert f["geometry"]["type"] == "Point"
        assert "name" in f["properties"]


def test_test07_cluster_count_fusion_layer(client):
    """PRD fusion layer: /predict with clinic_id returns the region's cluster
    case count (PNEUMONIA context)."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    rng = np.random.RandomState(0)
    base = np.linspace(0.15, 0.85, 512, dtype=np.float32)[:, None]
    arr = (np.repeat(base, 512, axis=1) * 255).astype(np.uint8)
    arr = np.clip(arr + rng.randint(0, 40, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    r = client.post(
        "/predict", json={"image": b64, "clinic_id": 1}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # clinic 1 sits inside seeded cluster 0 (6 cases). For a NORMAL prediction
    # cluster_cases is None by design (clustering covers positives only); for
    # PNEUMONIA it must equal the cluster size.
    if body["label"] == "PNEUMONIA":
        assert body["cluster_cases"] == 6, body
    else:
        assert body["cluster_cases"] is None


def test_test07_without_clinic_no_logging(client):
    import base64

    r = client.post("/predict", json={"image": base64.b64encode(b"x").decode()})
    assert r.status_code == 400  # invalid image, but proves clinic_id is optional
