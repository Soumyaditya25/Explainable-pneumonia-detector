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

const OutbreakMap = dynamic(() => import("@/components/OutbreakMap"), {
  ssr: false,
  loading: () => (
    <div className="flex min-h-72 items-center justify-center rounded-3xl border border-[#dce7df] bg-white text-sm text-[#75877d]">
      <span className="animate-pulse">Loading regional context…</span>
    </div>
  ),
});

const MAX_BYTES = 10 * 1024 * 1024;
const OK_TYPES = ["image/jpeg", "image/png"];

function Mark() {
  return (
    <svg viewBox="0 0 44 44" aria-hidden="true" className="h-11 w-11 shrink-0">
      <rect width="44" height="44" rx="15" fill="#163b30" />
      <path
        d="M22 10v10m0-6c-5-4-10-1-11 6-1 7 1 11 5 11 3 0 5-3 6-8m0-9c5-4 10-1 11 6 1 7-1 11-5 11-3 0-5-3-6-8m0-4v12"
        fill="none"
        stroke="#b9f2d2"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth="1.7"
      />
    </svg>
  );
}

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
    fetchClinics().then(setClinics).catch(() => setClinics([]));
  }, []);

  const accept = useCallback((f: File | null | undefined) => {
    if (!f) return;
    if (!OK_TYPES.includes(f.type)) {
      setError("Choose a JPEG or PNG chest X-ray to continue.");
      return;
    }
    if (f.size > MAX_BYTES) {
      setError("This image is over the 10 MB upload limit.");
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
      const response = await explainImage(file, clinicId === "" ? null : clinicId);
      setResult(response.result);
      setRoundtripMs(response.roundtrip_ms);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(
        message.includes("Failed to fetch")
          ? `The analysis service is unreachable at ${API_URL || "this site"}. Check that the backend is running and the proxy is configured.`
          : message,
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1360px] pb-12">
      <header className="flex flex-wrap items-center justify-between gap-5 border-b border-[#dfe8e1] py-5">
        <a href="#top" className="flex items-center gap-3" aria-label="LungSight home">
          <Mark />
          <span>
            <span className="block text-[17px] font-semibold tracking-[-0.04em] text-[#19382d]">
              LungSight
            </span>
            <span className="block text-[9px] font-semibold uppercase tracking-[0.2em] text-[#829188]">
              Imaging workspace
            </span>
          </span>
        </a>

        <nav aria-label="Main navigation" className="hidden items-center gap-8 text-[13px] font-medium text-[#64766c] md:flex">
          <a className="nav-link nav-link-active" href="#analyze">Analysis</a>
          <a className="nav-link" href="#regional-context">Regional context</a>
          <a className="nav-link" href="#about">About</a>
        </nav>

        <div
          className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-2 text-[11px] font-semibold tracking-[0.02em] ${
            isMockMode
              ? "border-amber-200 bg-amber-50 text-amber-800"
              : "border-[#cde8d7] bg-[#eef8f1] text-[#236b47]"
          }`}
        >
          <span className={`h-2 w-2 rounded-full ${isMockMode ? "bg-amber-500" : "animate-pulse bg-[#35a56c]"}`} />
          {isMockMode ? "Demo mode" : "Live model connected"}
          <span className="sr-only">{isMockMode ? "demo mode (no backend)" : "live backend"}</span>
        </div>
      </header>

      <main id="top">
        <section className="hero-enter relative grid gap-8 overflow-hidden py-10 sm:py-14 lg:grid-cols-[minmax(0,1fr)_320px] lg:items-end lg:py-[4.5rem]">
          <div className="pointer-events-none absolute -right-20 -top-20 -z-10 h-80 w-80 rounded-full bg-[#d8f0df] opacity-70 blur-3xl" />
          <div>
            <div className="mb-5 flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.2em] text-[#638071]">
              <span className="h-px w-8 bg-[#55a879]" />
              Research preview <span className="text-[#bdc9c1]">/</span> AI-assisted chest imaging
            </div>
            <h1 className="max-w-3xl text-[clamp(2.5rem,6vw,5rem)] font-semibold leading-[0.99] tracking-[-0.065em] text-[#17372b]">
              Explainable Pneumonia Detector
            </h1>
            <p className="mt-5 max-w-2xl text-lg leading-8 text-[#62756b] sm:text-xl">
              See the signal behind every scan.
              <span className="block text-[15px] leading-7 text-[#7c8d83]">
                A chest X-ray classifier with a visual explanation and a grounded draft report.
              </span>
            </p>
          </div>

          <aside className="rounded-3xl border border-[#dce8df] bg-white/75 p-5 shadow-[0_16px_48px_-36px_rgba(21,62,43,0.35)] backdrop-blur-sm">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#839188]">Active model</span>
              <span className="rounded-full bg-[#edf7f0] px-2.5 py-1 text-[9px] font-bold uppercase tracking-wider text-[#317451]">CPU ready</span>
            </div>
            <div className="mt-3 text-[21px] font-semibold tracking-[-0.04em] text-[#1c3c30]">DenseNet-121</div>
            <div className="mt-1 text-xs text-[#7b8a81]">Fine-tuned chest X-ray model</div>
            <div className="mt-4 flex items-center gap-2 border-t border-[#e8eee9] pt-4 text-xs text-[#52675b]">
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#eff7f1] text-[#327b52]">
                <svg viewBox="0 0 20 20" className="h-3.5 w-3.5" fill="none" aria-hidden="true"><path d="m4 10 4 4 8-8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
              </span>
              Model and explanation service ready
            </div>
          </aside>
        </section>

        <section id="analyze" className="scroll-mt-6">
          <div className="mb-4 flex items-end justify-between gap-4">
            <div>
              <div className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#829188]">01 <span className="mx-1 text-[#c0cbc3]">/</span> New analysis</div>
              <h2 className="mt-1 text-2xl font-semibold tracking-[-0.045em] text-[#1c3a2f]">Add a chest X-ray</h2>
            </div>
            {clinics.length > 0 && (
              <label className="flex items-center gap-2 text-xs font-medium text-[#63756b]">
                Reporting clinic
                <select
                  value={clinicId}
                  onChange={(e) => setClinicId(e.target.value === "" ? "" : Number(e.target.value))}
                  className="rounded-xl border border-[#dce7df] bg-white px-3 py-2.5 text-xs text-[#234534] outline-none transition focus:border-[#6eae82] focus:ring-4 focus:ring-[#d9efe0]"
                  data-testid="clinic-select"
                >
                  <option value="">None (skip logging)</option>
                  {clinics.map((clinic) => (
                    <option key={clinic.properties.id} value={clinic.properties.id}>{clinic.properties.name}</option>
                  ))}
                </select>
              </label>
            )}
          </div>

          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); accept(e.dataTransfer.files?.[0]); }}
            className={`upload-panel grid gap-0 overflow-hidden rounded-[28px] border bg-white shadow-[0_20px_60px_-46px_rgba(24,59,41,0.28)] transition ${dragging ? "border-[#53a775] ring-4 ring-[#d9efe0]" : "border-[#dfe9e2]"}`}
          >
            <div className="grid lg:grid-cols-[minmax(0,1.35fr)_minmax(280px,0.65fr)]">
              <div className="p-5 sm:p-7">
                <div className="relative flex min-h-[218px] flex-col items-center justify-center rounded-[22px] border border-dashed border-[#bed5c5] bg-[#f5faf6] px-5 py-8 text-center transition-colors hover:bg-[#f0f8f2] sm:min-h-[246px]">
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-[#d9e9dd] bg-white text-[#398259] shadow-sm">
                    {file && preview ? (
                      <img src={preview} alt="" className="h-full w-full rounded-2xl object-cover" />
                    ) : (
                      <svg viewBox="0 0 32 32" className="h-7 w-7" fill="none" aria-hidden="true">
                        <path d="M16 21V6m0 0-5 5m5-5 5 5M7 19v7h18v-7" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    )}
                  </div>
                  <p className="max-w-md text-base font-semibold text-[#284b38]">
                    {file ? file.name : "Drop an X-ray here"}
                  </p>
                  <p className="mt-1 text-sm text-[#829188]">
                    {file ? `${(file.size / 1024 / 1024).toFixed(2)} MB · ready to analyze` : "or browse your files to choose a radiograph"}
                  </p>
                  <div className="mt-5 flex flex-wrap justify-center gap-2">
                    <button type="button" onClick={() => inputRef.current?.click()} className="rounded-xl border border-[#d6e3d9] bg-white px-4 py-2.5 text-sm font-semibold text-[#375544] shadow-sm transition hover:-translate-y-0.5 hover:border-[#9bbca5] hover:shadow-md">
                      {file ? "Choose another" : "Browse files"}
                    </button>
                    <button type="button" onClick={analyze} disabled={!file || loading} className="inline-flex items-center gap-2 rounded-xl bg-[#1d6b46] px-5 py-2.5 text-sm font-semibold text-white shadow-[0_8px_18px_-10px_rgba(29,107,70,0.9)] transition hover:-translate-y-0.5 hover:bg-[#185b3b] hover:shadow-lg disabled:translate-y-0 disabled:cursor-not-allowed disabled:bg-[#a6b9ad] disabled:shadow-none" data-testid="analyze-button">
                      {loading ? "Analyzing…" : "Analyze X-ray"}
                      {!loading && <svg viewBox="0 0 20 20" className="h-4 w-4" fill="none" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>}
                    </button>
                  </div>
                  <input ref={inputRef} type="file" accept="image/jpeg,image/png" className="hidden" onChange={(e) => accept(e.target.files?.[0])} />
                </div>
                {error && <div className="mt-4 rounded-xl border border-[#f2d0c7] bg-[#fff7f4] px-4 py-3 text-sm text-[#9b4739]" role="alert">{error}</div>}
                {loading && <div className="mt-4 flex items-center gap-3 rounded-xl bg-[#f2f8f3] px-4 py-3 text-sm text-[#426b52]" role="status"><span className="h-2 w-2 animate-pulse rounded-full bg-[#3b9b63]" />Running the classifier and building the Grad-CAM explanation…</div>}
              </div>

              <div className="border-t border-[#e8eee9] bg-[#fbfdfb] p-5 sm:p-7 lg:border-l lg:border-t-0">
                <div className="text-[10px] font-bold uppercase tracking-[0.16em] text-[#8b9a91]">Your analysis includes</div>
                <div className="mt-5 space-y-4">
                  {[
                    ["01", "Model prediction", "NORMAL or PNEUMONIA with confidence"],
                    ["02", "Visual evidence", "Grad-CAM overlay and lung-zone estimate"],
                    ["03", "Grounded draft", "Report generated from model fields only"],
                  ].map(([number, title, description]) => (
                    <div key={number} className="flex gap-3">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[#eaf4ed] text-[10px] font-bold text-[#427d57]">{number}</span>
                      <div><p className="text-sm font-semibold text-[#365341]">{title}</p><p className="mt-0.5 text-xs leading-5 text-[#829188]">{description}</p></div>
                    </div>
                  ))}
                </div>
                <div className="mt-6 rounded-2xl border border-[#e5ece6] bg-white p-4">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-xs font-semibold text-[#51685a]">Accepted image</span>
                    <span className="rounded-full bg-[#f0f6f1] px-2.5 py-1 text-[10px] font-bold text-[#54745f]">JPEG · PNG</span>
                  </div>
                  <p className="mt-2 text-xs text-[#87958c]">Maximum file size 10 MB. Research use only.</p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {result && preview && (
          <section className="result-enter mt-12" aria-live="polite">
            <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
              <div>
                <div className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#829188]">02 <span className="mx-1 text-[#c0cbc3]">/</span> Analysis result</div>
                <h2 className="mt-1 text-2xl font-semibold tracking-[-0.045em] text-[#1c3a2f]">What the model saw</h2>
              </div>
              <div className="flex items-center gap-2 rounded-full border border-[#dfe9e2] bg-white px-3 py-2 text-[11px] font-medium text-[#68796f]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#49a16a]" />Analysis complete
              </div>
            </div>
            <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(350px,0.85fr)]">
              <HeatmapOverlay originalSrc={preview} heatmapBase64={result.heatmap_png_base64} />
              <div className="space-y-5">
                <PredictionCard result={result} roundtripMs={roundtripMs} />
                <ReportPanel result={result} />
              </div>
            </div>
          </section>
        )}

        <section id="regional-context" className="scroll-mt-8 mt-14 border-t border-[#dfe8e1] pt-10">
          <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#829188]">03 <span className="mx-1 text-[#c0cbc3]">/</span> Aggregate surveillance</div>
              <h2 className="mt-1 text-2xl font-semibold tracking-[-0.045em] text-[#1c3a2f]">Regional context</h2>
              <p className="mt-1 max-w-2xl text-sm leading-6 text-[#7a8b81]">Clinic-level clusters provide regional context. Individual patient locations are not shown.</p>
            </div>
          </div>
          <OutbreakMap />
        </section>

        <footer id="about" className="mt-12 flex flex-col gap-3 border-t border-[#dfe8e1] pt-5 text-[11px] leading-5 text-[#809087] sm:flex-row sm:items-center sm:justify-between">
          <p>This research preview is decision support, not a medical diagnosis. A qualified clinician must interpret every result.</p>
          <p className="shrink-0 font-medium tracking-wide">LUNGSIGHT <span className="mx-1 text-[#b3c0b7]">·</span> MODEL-ASSISTED REVIEW</p>
        </footer>
      </main>
    </div>
  );
}
