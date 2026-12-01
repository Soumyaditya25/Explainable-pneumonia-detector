/**
 * API client for the Explainable Pneumonia Detector frontend (Phase 5-7).
 *
 * PRD 5.1 contract: JSON with a BASE64 image (not multipart).
 *   POST /explain     -> prediction + Grad-CAM heatmap + lung zone (+ cluster count)
 *   POST /report      -> grounded LLM report from structured findings
 *   GET  /clinics     -> geocoded CLINICS GeoJSON (clinic selector)
 *   GET  /outbreak-map-> ST_ClusterDBSCAN clusters GeoJSON (React-Leaflet)
 *
 * Modes (NEXT_PUBLIC_API_MODE):
 *   live (default) -> real FastAPI at NEXT_PUBLIC_API_URL (default :8000)
 *   mock           -> canned response + canvas-generated heatmap, no backend
 */

export interface LungZone {
  centroid: number[];
  laterality: string;
  vertical_zone: string;
  label: string;
}

export interface ExplainResult {
  label: string; // 'NORMAL' | 'PNEUMONIA'
  confidence: number; // 0..1
  model: string;
  latency_ms: number;
  heatmap_png_base64: string;
  lung_zone: LungZone;
  lung_bbox_fraction: number;
  low_confidence_explanation: boolean;
  cluster_cases: number | null;
}

export interface ReportResult {
  report: string;
  stub: boolean;
  model: string | null;
  filtered: boolean;
  note: string;
}

export interface ClinicFeature {
  type: "Feature";
  geometry: { type: "Point"; coordinates: [number, number] };
  properties: { id: number; name: string };
}

export interface ClusterFeature {
  type: "Feature";
  geometry: { type: "Point"; coordinates: [number, number] };
  properties: { cluster_id: number; case_count: number; clinics: string };
}

export interface FeatureCollection<F> {
  type: "FeatureCollection";
  features: F[];
  properties?: Record<string, unknown>;
}

/** "" (empty) = same-origin relative paths, proxied by next.config rewrites. */
export const API_URL = (() => {
  const mode = process.env.NEXT_PUBLIC_API_MODE;
  // "proxy": same-origin relative paths, forwarded by Next rewrites to the
  // backend. This is required when the frontend is reached through a tunnel.
  if (mode === "proxy") return "";
  return process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
})();
const MOCK = process.env.NEXT_PUBLIC_API_MODE === "mock";

export const isMockMode = MOCK;

function readAsDataURL(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read the selected file"));
    reader.readAsDataURL(file);
  });
}

/** Mock Grad-CAM: warm radial blob over the left-center of a 224x224 canvas. */
function mockHeatmapBase64(): string {
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("canvas unavailable");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 224, 224);
  const g = ctx.createRadialGradient(100, 100, 8, 100, 100, 95);
  g.addColorStop(0, "rgba(255, 60, 0, 0.90)");
  g.addColorStop(0.45, "rgba(255, 190, 0, 0.50)");
  g.addColorStop(1, "rgba(0, 90, 255, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 224, 224);
  return canvas.toDataURL("image/png").split(",")[1];
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status})`;
    try {
      const parsed = await res.json();
      if (typeof parsed.detail === "string") detail = parsed.detail;
    } catch {
      /* non-JSON error body — keep the generic message */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function explainImage(
  file: File,
  clinicId?: number | null,
): Promise<{ result: ExplainResult; roundtrip_ms: number }> {
  const started = performance.now();

  if (MOCK) {
    await new Promise((r) => setTimeout(r, 250));
    const result: ExplainResult = {
      label: "PNEUMONIA",
      confidence: 0.96,
      model: "mock-model (NEXT_PUBLIC_API_MODE=mock)",
      latency_ms: 250,
      heatmap_png_base64: mockHeatmapBase64(),
      lung_zone: {
        centroid: [0.42, 0.45],
        laterality: "right",
        vertical_zone: "lower",
        label: "right lower lung zone",
      },
      lung_bbox_fraction: 0.94,
      low_confidence_explanation: false,
      cluster_cases: 6,
    };
    return { result, roundtrip_ms: Math.round(performance.now() - started) };
  }

  const dataUrl = await readAsDataURL(file); // server strips the data-URL prefix
  const result = await post<ExplainResult>("/explain", {
    image: dataUrl,
    clinic_id: clinicId ?? null,
  });
  return { result, roundtrip_ms: Math.round(performance.now() - started) };
}

/** POST /report — grounded LLM report (async vs the inference budget). */
export async function fetchReport(
  result: Pick<ExplainResult, "label" | "confidence" | "lung_zone">,
): Promise<ReportResult> {
  if (MOCK) {
    await new Promise((r) => setTimeout(r, 600));
    return {
      report:
        "The model classifies this chest radiograph as PNEUMONIA (confidence 96%). " +
        "The highest Grad-CAM activation is localised to the right lower lung zone.",
      stub: false,
      model: "mock-llm",
      filtered: false,
      note: "demo mode",
    };
  }
  return post<ReportResult>("/report", {
    label: result.label,
    confidence: result.confidence,
    lung_zone: result.lung_zone,
  });
}

/** GET /clinics — geocoded clinic list for the selector (US-03). */
export async function fetchClinics(): Promise<ClinicFeature[]> {
  if (MOCK) {
    return [
      { type: "Feature", geometry: { type: "Point", coordinates: [120.984, 14.5995] }, properties: { id: 1, name: "Barangay Health Station Alpha" } },
      { type: "Feature", geometry: { type: "Point", coordinates: [121.001, 14.6075] }, properties: { id: 3, name: "Barangay Health Station Beta" } },
    ];
  }
  const res = await fetch(`${API_URL}/clinics`);
  if (!res.ok) return [];
  const fc = (await res.json()) as FeatureCollection<ClinicFeature>;
  return fc.features;
}

/** GET /outbreak-map — ST_ClusterDBSCAN cluster centroids (GeoJSON). */
export async function fetchOutbreakMap(): Promise<{
  clusters: ClusterFeature[];
  properties: Record<string, unknown> | null;
}> {
  if (MOCK) {
    return {
      clusters: [
        { type: "Feature", geometry: { type: "Point", coordinates: [120.984, 14.5995] }, properties: { cluster_id: 0, case_count: 6, clinics: "Alpha; Outreach A" } },
        { type: "Feature", geometry: { type: "Point", coordinates: [121.001, 14.6075] }, properties: { cluster_id: 1, case_count: 6, clinics: "Beta; Outreach B" } },
      ],
      properties: { db: true, min_cases: 5, suppressed: 0 },
    };
  }
  const res = await fetch(`${API_URL}/outbreak-map`);
  if (!res.ok) return { clusters: [], properties: null };
  const fc = (await res.json()) as FeatureCollection<ClusterFeature>;
  return { clusters: fc.features, properties: fc.properties ?? null };
}
