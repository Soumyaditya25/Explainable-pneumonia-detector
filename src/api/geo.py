"""Feature 5 — geospatial outbreak pipeline (PRD sections 4.5, 5.1, TEST-07).

PostgreSQL + PostGIS stores geocoded CLINICS (GEOMETRY Point, SRID 4326 with
a GiST index) and PREDICTIONS (optional clinic FK, label, confidence, latency,
timestamp — no patient-identifying data). ST_ClusterDBSCAN groups recent
pneumonia-positive cases into spatial clusters; clusters below the
k-anonymity threshold (OUTBREAK_MIN_CASES, default 5) are suppressed to
protect re-identification at low-volume clinics (PRD US-03 / risk register).

DATABASE_URL (psycopg DSN, e.g. postgresql://pneumonia:pneumonia@localhost:5432/pneumonia)
controls connectivity. When it is unset or the database is unreachable, every
function degrades gracefully to empty results so the rest of the API and the
frontend keep working without PostGIS running.
"""
from __future__ import annotations

import logging
import math
import os

import psycopg

log = logging.getLogger(__name__)

# Clustering parameters (metres via Web-Mercator; hotspots are km apart so the
# ~1/cos(lat) distortion is far below the 50 m TEST-07 tolerance).
EPS_M = float(os.environ.get("OUTBREAK_EPS_M", "75"))
MIN_POINTS = int(os.environ.get("OUTBREAK_MIN_POINTS", "3"))
MIN_CASES = int(os.environ.get("OUTBREAK_MIN_CASES", "5"))  # k-anonymity
WINDOW_DAYS = int(os.environ.get("OUTBREAK_WINDOW_DAYS", "30"))

# Two synthetic hotspots ~1.8 km apart (Manila demo area), each with two
# clinics placed symmetrically ±20 m from the hotspot centre. 12 seeded
# pneumonia-positive predictions (3 per clinic) -> exactly 2 clusters whose
# centroids sit on the hotspot centres (TEST-07: >=2 clusters, within 50 m).
HOTSPOTS = {
    "A": (120.9840, 14.5995),
    "B": (121.0010, 14.6075),
}
CLINICS = [
    # (id, name, lon, lat) — offset ~20 m north/south of each hotspot centre
    (1, "Barangay Health Station Alpha", HOTSPOTS["A"][0], HOTSPOTS["A"][1] + 0.00018),
    (2, "Lung Center Outreach Clinic A", HOTSPOTS["A"][0], HOTSPOTS["A"][1] - 0.00018),
    (3, "Barangay Health Station Beta", HOTSPOTS["B"][0], HOTSPOTS["B"][1] + 0.00018),
    (4, "Lung Center Outreach Clinic B", HOTSPOTS["B"][0], HOTSPOTS["B"][1] - 0.00018),
]
# (id, clinic_id) x 12 — 3 pneumonia-positive predictions per clinic
PREDICTIONS = [
    (i, cid) for cid in (1, 2, 3, 4) for i in range((cid - 1) * 3 + 1, (cid - 1) * 3 + 4)
]


def dsn() -> str:
    return os.environ.get("DATABASE_URL", "")


def available() -> bool:
    """True when DATABASE_URL is set and a connection succeeds."""
    if not dsn():
        return False
    try:
        with psycopg.connect(dsn(), connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error as exc:
        log.warning("PostGIS unavailable: %s", exc)
        return False


def init_db() -> None:
    """Create schema (idempotent) and seed CLINICS + demo PREDICTIONS.

    Called at app startup when DATABASE_URL is set; also usable standalone:
        DATABASE_URL=... python -m src.api.geo
    """
    if not dsn():
        return
    with psycopg.connect(dsn()) as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS postgis")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS clinics (
                id        SERIAL PRIMARY KEY,
                name      TEXT NOT NULL,
                location  geometry(Point, 4326) NOT NULL
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS clinics_location_gist "
            "ON clinics USING GIST (location)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY,
                label       TEXT NOT NULL,
                confidence  real,
                latency_ms  real,
                clinic_id   INTEGER REFERENCES clinics(id),
                location    geometry(Point, 4326),
                created_at  timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS predictions_clinic_idx "
            "ON predictions (clinic_id)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS predictions_location_gist "
            "ON predictions USING GIST (location)"
        )

        # Seed clinics idempotently (demo data only; real rows come from the API)
        cur.execute("SELECT count(*) FROM clinics")
        if cur.fetchone()[0] == 0:
            for cid, name, lon, lat in CLINICS:
                cur.execute(
                    "INSERT INTO clinics (id, name, location) VALUES "
                    "(%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326))",
                    (cid, name, lon, lat),
                )
            # Seed the 12 TEST-07 predictions only when the table is empty too
            cur.execute("SELECT count(*) FROM predictions")
            if cur.fetchone()[0] == 0:
                for pid, clinic_id in PREDICTIONS:
                    lon = next(c[2] for c in CLINICS if c[0] == clinic_id)
                    lat = next(c[3] for c in CLINICS if c[0] == clinic_id)
                    cur.execute(
                        "INSERT INTO predictions "
                        "(id, label, confidence, latency_ms, clinic_id, location) "
                        "VALUES (%s, 'PNEUMONIA', 0.97, 120.0, %s, "
                        "ST_SetSRID(ST_MakePoint(%s, %s), 4326))",
                        (pid, clinic_id, lon, lat),
                    )
        conn.commit()


def clinics_geojson() -> dict:
    """Geocoded CLINICS list for the frontend dropdown (US-03)."""
    if not dsn():
        return {"type": "FeatureCollection", "features": []}
    try:
        with psycopg.connect(dsn(), connect_timeout=2) as conn:
            rows = conn.execute(
                "SELECT id, name, ST_X(location) lon, ST_Y(location) lat "
                "FROM clinics ORDER BY id"
            ).fetchall()
    except psycopg.Error as exc:
        log.warning("clinics query failed: %s", exc)
        return {"type": "FeatureCollection", "features": []}
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"id": cid, "name": name},
            }
            for cid, name, lon, lat in rows
        ],
    }


def record_prediction(
    label: str,
    confidence: float | None,
    latency_ms: float | None,
    clinic_id: int | None,
) -> int | None:
    """Insert a prediction log row (geocoded to its reporting clinic).

    Returns the new row id, or None when the DB is down / no clinic selected
    (prediction logging is optional per PRD — never blocks the response).
    """
    if not dsn() or clinic_id is None:
        return None
    try:
        with psycopg.connect(dsn(), connect_timeout=2) as conn:
            row = conn.execute(
                """
                INSERT INTO predictions (label, confidence, latency_ms, clinic_id, location)
                SELECT %s, %s, %s, c.id, c.location FROM clinics c WHERE c.id = %s
                RETURNING id
                """,
                (label, confidence, latency_ms, clinic_id),
            ).fetchone()
            conn.commit()
            return row[0] if row else None
    except psycopg.Error as exc:
        log.warning("prediction insert failed: %s", exc)
        return None


def _cluster_rows() -> list[tuple[int, int, float, float, str]]:
    """(cluster_id, case_count, centroid_lon, centroid_lat, clinic_names)."""
    with psycopg.connect(dsn()) as conn:
        rows = conn.execute(
            """
            WITH cases AS (
                SELECT p.id, p.clinic_id, c.name, c.location,
                       ST_Transform(c.location, 3857) AS merc
                FROM predictions p
                JOIN clinics c ON c.id = p.clinic_id
                WHERE p.label = 'PNEUMONIA'
                  AND p.created_at >= now() - make_interval(days => %s)
            ),
            clustered AS (
                SELECT *,
                       ST_ClusterDBSCAN(merc, eps := %s, minpoints := %s) OVER () AS cid
                FROM cases
            )
            SELECT cid, count(*) AS n,
                   ST_X(ST_Centroid(ST_Collect(location))) AS lon,
                   ST_Y(ST_Centroid(ST_Collect(location))) AS lat,
                   string_agg(DISTINCT name, '; ' ORDER BY name) AS names
            FROM clustered
            WHERE cid IS NOT NULL
            GROUP BY cid
            HAVING count(*) >= %s
            ORDER BY cid
            """,
            (WINDOW_DAYS, EPS_M, MIN_POINTS, MIN_CASES),
        ).fetchall()
    return [
        (int(cid), int(n), float(lon), float(lat), names)
        for cid, n, lon, lat, names in rows
    ]


def outbreak_geojson() -> dict:
    """GET /outbreak-map — cluster centroids as GeoJSON (PRD 4.5 serving).

    Features carry cluster_id, case_count (post-suppression) and the member
    clinic names. Suppressed clusters are counted in `properties.suppressed`
    so the UI can show that k-anonymity filtering happened without revealing
    where the small clusters are.
    """
    empty = {
        "type": "FeatureCollection",
        "features": [],
        "properties": {
            "db": available(),
            "eps_m": EPS_M,
            "min_cases": MIN_CASES,
            "suppressed": 0,
            "note": "" if dsn() else "DATABASE_URL not set",
        },
    }
    if not dsn():
        return empty
    try:
        rows = _cluster_rows()
    except psycopg.Error as exc:
        log.warning("cluster query failed: %s", exc)
        empty["properties"]["note"] = f"query failed: {exc}"
        return empty

    # suppressed count (clusters below k-anonymity, positions NOT revealed)
    try:
        with psycopg.connect(dsn(), connect_timeout=2) as conn:
            suppressed = conn.execute(
                """
                WITH cases AS (
                    SELECT ST_Transform(c.location, 3857) AS merc
                    FROM predictions p JOIN clinics c ON c.id = p.clinic_id
                    WHERE p.label = 'PNEUMONIA'
                      AND p.created_at >= now() - make_interval(days => %s)
                ),
                clustered AS (
                    SELECT ST_ClusterDBSCAN(merc, eps := %s, minpoints := %s)
                           OVER () AS cid FROM cases
                )
                SELECT count(*) FROM (
                    SELECT cid, count(*) n FROM clustered
                    WHERE cid IS NOT NULL GROUP BY cid HAVING count(*) < %s
                ) small
                """,
                (WINDOW_DAYS, EPS_M, MIN_POINTS, MIN_CASES),
            ).fetchone()[0]
    except psycopg.Error:
        suppressed = 0

    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                "properties": {
                    "cluster_id": cid,
                    "case_count": n,
                    "clinics": names,
                },
            }
            for cid, n, lon, lat, names in rows
        ],
        "properties": {
            "db": True,
            "eps_m": EPS_M,
            "min_cases": MIN_CASES,
            "suppressed": int(suppressed),
            "note": "",
        },
    }


def cluster_cases_for_clinic(clinic_id: int) -> int | None:
    """Cases in the cluster containing this clinic's region (fusion layer,
    PRD 2: 'updated cluster count for that clinic's region'). None if not
    clustered / DB down / not pneumonia-positive context."""
    if not dsn():
        return None
    try:
        rows = _cluster_rows()
    except psycopg.Error:
        return None
    try:
        with psycopg.connect(dsn(), connect_timeout=2) as conn:
            row = conn.execute(
                "SELECT ST_X(location), ST_Y(location) FROM clinics WHERE id = %s",
                (clinic_id,),
            ).fetchone()
    except psycopg.Error:
        return None
    if not row:
        return None
    lon, lat = row
    for _cid, n, clon, clat, _names in rows:
        # within the cluster's ~epsneighbourhood (generous 150 m)
        if _haversine_m(lon, lat, clon, clat) <= max(EPS_M * 2, 150):
            return n
    return 0


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


if __name__ == "__main__":  # python -m src.api.geo
    init_db()
    print(f"seeded: {len(clinics_geojson()['features'])} clinics, "
          f"{len(outbreak_geojson()['features'])} clusters")
