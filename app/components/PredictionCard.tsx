"use client";

import type { ExplainResult } from "@/lib/api";

const DISCLAIMER =
  "Research decision support only. This is not a medical diagnosis; a qualified clinician must interpret the result.";

export default function PredictionCard({
  result,
  roundtripMs,
}: {
  result: ExplainResult;
  roundtripMs: number | null;
}) {
  const pneumonia = result.label === "PNEUMONIA";
  const pct = Math.round(result.confidence * 100);
  const withinBudget = roundtripMs !== null ? roundtripMs < 2000 : result.latency_ms < 2000;

  return (
    <section className="rounded-[26px] border border-[#dfe9e2] bg-white p-5 shadow-[0_18px_50px_-42px_rgba(24,59,41,0.38)] sm:p-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="text-[10px] font-bold uppercase tracking-[0.17em] text-[#87948c]">Model classification</div>
          <div className={`mt-3 inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-sm font-bold tracking-[0.02em] ${pneumonia ? "bg-[#fff0eb] text-[#ae4e3d]" : "bg-[#edf8f0] text-[#287249]"}`} data-testid="prediction-label">
            <span className={`h-2 w-2 rounded-full ${pneumonia ? "bg-[#d66a55]" : "bg-[#43a66d]"}`} />
            {result.label}
          </div>
        </div>
        <span className="max-w-[48%] truncate rounded-lg bg-[#f5f8f5] px-2.5 py-1.5 text-[10px] font-medium text-[#77877d]" title={result.model}>{result.model}</span>
      </div>

      <div className="mt-6 rounded-2xl bg-[#f7faf7] p-4">
        <div className="flex items-end justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-[#728279]">Confidence</p>
            <p className="mt-1 text-[2.5rem] font-semibold leading-none tracking-[-0.07em] text-[#1c3b2d]" data-testid="confidence">{pct}<span className="ml-0.5 text-xl text-[#668171]">%</span></p>
          </div>
          <span className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[#87978d]">Prediction score</span>
        </div>
        <div className="mt-4 h-2 overflow-hidden rounded-full bg-[#e4ece6]">
          <div className={`h-full rounded-full transition-[width] duration-700 ${pneumonia ? "bg-gradient-to-r from-[#e79a72] to-[#cf5c48]" : "bg-gradient-to-r from-[#72c090] to-[#25804d]"}`} style={{ width: `${pct}%` }} />
        </div>
      </div>

      <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-4">
        <div><dt className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#8b9890]">Lung zone</dt><dd className="mt-1 text-sm font-medium text-[#3c5546]">{result.lung_zone.label}</dd></div>
        <div><dt className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#8b9890]">CAM in lung area</dt><dd className="mt-1 text-sm font-medium text-[#3c5546]">{(result.lung_bbox_fraction * 100).toFixed(1)}%</dd></div>
        <div><dt className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#8b9890]">Model time</dt><dd className="mt-1 font-mono text-sm text-[#3c5546]">{result.latency_ms.toFixed(1)} ms</dd></div>
        <div><dt className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#8b9890]">Browser round trip</dt><dd className="mt-1 font-mono text-sm text-[#3c5546]">{roundtripMs !== null ? `${roundtripMs} ms` : "—"}</dd></div>
        {result.cluster_cases !== null && <div className="col-span-2 flex items-center justify-between border-t border-[#e9eee9] pt-3"><dt className="text-xs font-medium text-[#75857b]">Reporting clinic cluster</dt><dd className="rounded-full bg-[#eff6f0] px-2.5 py-1 text-xs font-semibold text-[#3f7953]" data-testid="cluster-cases">{result.cluster_cases} cases</dd></div>}
      </dl>

      <div className={`mt-5 flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-semibold ${withinBudget ? "bg-[#eef8f1] text-[#39724e]" : "bg-[#fff6e8] text-[#926522]"}`} data-testid="latency-budget">
        <span className="flex h-5 w-5 items-center justify-center rounded-full bg-white/80">{withinBudget ? "✓" : "!"}</span>
        {withinBudget ? "Within the 2 second analysis target" : `Over analysis target · ${roundtripMs ?? result.latency_ms} ms`}
      </div>

      {result.low_confidence_explanation && <div className="mt-3 rounded-xl border border-[#f0dfbc] bg-[#fffaf0] px-3 py-2.5 text-xs leading-5 text-[#8a672b]">The heatmap falls mostly outside the lung fields. Interpret this explanation with extra caution.</div>}
      <p className="mt-4 border-t border-[#edf1ed] pt-3 text-[11px] leading-5 text-[#89968e]">{DISCLAIMER}</p>
    </section>
  );
}
