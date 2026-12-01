"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import HeatmapOverlay from "@/components/HeatmapOverlay";
import PredictionCard from "@/components/PredictionCard";
import ReportPanel from "@/components/ReportPanel";
import {
  API_URL,
  explainImage,
  fetchClinics,
  isMockMode,
  type ClinicFeature,
  type ExplainResult,
} from "@/lib/api";

// Leaflet needs `window` — load the map client-only (no SSR prerender).
const OutbreakMap = dynamic(() => import("@/components/OutbreakMap"), {
  ssr: false,
  loading: () => (
    <div className="flex h-80 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-sm text-slate-400">
      <span className="animate-pulse">Loading outbreak map…</span>
    </div>
  ),
});

const MAX_BYTES = 10 * 1024 * 1024; // PRD: <= 10 MB (mirrors the API's TEST-04 rule)
const OK_TYPES = ["image/jpeg", "image/png"];

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<ExplainResult | null>(null);
  const [roundtripMs, setRoundtripMs] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [clinics, setClinics] = useState<ClinicFeature[]>([]);
  const [clinicId, setClinicId] = useState<number | "">("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchClinics()
      .then(setClinics)
      .catch(() => setClinics([])); // map/selector degrade silently
  }, []);

  const accept = useCallback((f: File | null | undefined) => {
    if (!f) return;
    if (!OK_TYPES.includes(f.type)) {
      setError("Unsupported file type — please upload a JPEG or PNG chest X-ray.");
      return;
    }
    if (f.size > MAX_BYTES) {
      setError("File too large — the limit is 10 MB.");
      return;
    }
    setError(null);
    setResult(null);
    setRoundtripMs(null);
    setFile(f);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(f);
    });
  }, []);

  const analyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const { result, roundtrip_ms } = await explainImage(
        file,
        clinicId === "" ? null : clinicId,
      );
      setResult(result);
      setRoundtripMs(roundtrip_ms);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(
        msg.includes("Failed to fetch")
          ? `Backend not reachable at ${
              API_URL || "(same origin — next.config rewrites)"
            } — start uvicorn (see README) or set NEXT_PUBLIC_API_MODE=mock.`
          : msg,
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-50">
            Explainable Pneumonia Detector
          </h1>
          <p className="text-sm text-slate-400">
            Chest X-ray classification with Grad-CAM, grounded LLM report and
            outbreak map · PRD TEST-05
          </p>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${
            isMockMode
              ? "bg-amber-500/20 text-amber-300"
              : "bg-sky-500/20 text-sky-300"
          }`}
        >
          {isMockMode ? "demo mode (no backend)" : "live backend"}
        </span>
      </header>

      {/* ---- upload ---- */}
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          accept(e.dataTransfer.files?.[0]);
        }}
        className={`rounded-xl border-2 border-dashed p-6 transition-colors ${
          dragging
            ? "border-emerald-400 bg-emerald-500/5"
            : "border-slate-700 bg-slate-900/60"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="text-sm text-slate-300">
            {file ? (
              <span className="font-medium text-slate-100">
                {file.name}{" "}
                <span className="text-slate-400">
                  ({(file.size / 1024 / 1024).toFixed(2)} MB)
                </span>
              </span>
            ) : (
              <span>
                Drag &amp; drop a chest X-ray here, or{" "}
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="font-medium text-emerald-400 underline underline-offset-2 hover:text-emerald-300"
                >
                  browse
                </button>{" "}
                — JPEG/PNG, max 10 MB
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {clinics.length > 0 && (
              <label className="flex items-center gap-2 text-xs text-slate-400">
                Reporting clinic
                <select
                  value={clinicId}
                  onChange={(e) =>
                    setClinicId(e.target.value === "" ? "" : Number(e.target.value))
                  }
                  className="rounded-lg border border-slate-600 bg-slate-900 px-2 py-2 text-xs text-slate-200"
                  data-testid="clinic-select"
                >
                  <option value="">None (skip logging)</option>
                  {clinics.map((c) => (
                    <option key={c.properties.id} value={c.properties.id}>
                      {c.properties.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="rounded-lg border border-slate-600 px-4 py-2 text-sm text-slate-200 hover:bg-slate-800"
            >
              Choose file
            </button>
            <button
              type="button"
              onClick={analyze}
              disabled={!file || loading}
              className="rounded-lg bg-emerald-600 px-5 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
              data-testid="analyze-button"
            >
              {loading ? "Analyzing…" : "Analyze"}
            </button>
          </div>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png"
          className="hidden"
          onChange={(e) => accept(e.target.files?.[0])}
        />
      </section>

      {loading && (
        <p className="animate-pulse text-sm text-slate-400">
          Running Grad-CAM explanation…
        </p>
      )}

      {error && (
        <div
          className="rounded-lg bg-red-500/10 px-4 py-3 text-sm text-red-300"
          role="alert"
        >
          {error}
        </div>
      )}

      {/* ---- result ---- */}
      {result && preview && (
        <section className="grid gap-6 md:grid-cols-2">
          <div className="space-y-6">
            <div>
              <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
                Explanation
              </h2>
              <HeatmapOverlay
                originalSrc={preview}
                heatmapBase64={result.heatmap_png_base64}
              />
            </div>
            <ReportPanel result={result} />
          </div>
          <div>
            <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
              Prediction
            </h2>
            <PredictionCard result={result} roundtripMs={roundtripMs} />
          </div>
        </section>
      )}

      {!result && !loading && (
        <p className="text-xs text-slate-500">
          The model returns a NORMAL / PNEUMONIA label with a Grad-CAM heatmap
          showing which regions drove the decision, plus a grounded LLM report.
          Results are decision support for research — not a diagnosis.
        </p>
      )}

      {/* ---- outbreak map (US-03, always visible) ---- */}
      <section>
        <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
          Outbreak map · pneumonia cases by reporting clinic
        </h2>
        <OutbreakMap />
      </section>
    </main>
  );
}
