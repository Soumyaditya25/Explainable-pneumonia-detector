"use client";

import type { ExplainResult } from "@/lib/api";

const DISCLAIMER =
  "AI-generated decision support for research and education only. This is not a " +
  "medical diagnosis — a qualified clinician must interpret any result.";

/**
 * Prediction card: label, confidence, model, latencies, lung zone and the
 * PRD US-02 low-confidence-explanation flag.
 */
export default function PredictionCard({
  result,
  roundtripMs,
}: {
  result: ExplainResult;
  roundtripMs: number | null;
}) {
  const pneumonia = result.label === "PNEUMONIA";
  const pct = Math.round(result.confidence * 100);
  const withinBudget =
    roundtripMs !== null ? roundtripMs < 2000 : result.latency_ms < 2000;

  return (
    <div className="space-y-4 rounded-xl border border-slate-700 bg-slate-900 p-5">
      <div className="flex items-center justify-between">
        <span
          className={`rounded-full px-3 py-1 text-sm font-semibold ${
            pneumonia
              ? "bg-red-500/20 text-red-300"
              : "bg-emerald-500/20 text-emerald-300"
          }`}
          data-testid="prediction-label"
        >
          {result.label}
        </span>
        <span className="font-mono text-xs text-slate-400">{result.model}</span>
      </div>

      <div>
        <div className="flex justify-between text-sm">
          <span className="text-slate-400">Confidence</span>
          <span className="font-mono text-slate-100" data-testid="confidence">
            {pct}%
          </span>
        </div>
        <div className="mt-1 h-2 rounded-full bg-slate-700">
          <div
            className={`h-2 rounded-full ${
              pneumonia ? "bg-red-500" : "bg-emerald-500"
            }`}
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
        <dt className="text-slate-400">Server inference</dt>
        <dd className="text-right font-mono text-slate-200">
          {result.latency_ms.toFixed(1)} ms
        </dd>
        <dt className="text-slate-400">Round trip (browser)</dt>
        <dd className="text-right font-mono text-slate-200">
          {roundtripMs !== null ? `${roundtripMs} ms` : "—"}
        </dd>
        <dt className="text-slate-400">Lung zone</dt>
        <dd className="text-right text-slate-200">{result.lung_zone.label}</dd>
        <dt className="text-slate-400">CAM in lung bbox</dt>
        <dd className="text-right font-mono text-slate-200">
          {(result.lung_bbox_fraction * 100).toFixed(1)}%
        </dd>
        {result.cluster_cases !== null && (
          <>
            <dt className="text-slate-400">Clinic cluster</dt>
            <dd className="text-right font-mono text-slate-200" data-testid="cluster-cases">
              {result.cluster_cases} cases
            </dd>
          </>
        )}
      </dl>

      <div
        className={`rounded-lg px-3 py-2 text-xs ${
          withinBudget
            ? "bg-emerald-500/10 text-emerald-300"
            : "bg-amber-500/10 text-amber-300"
        }`}
        data-testid="latency-budget"
      >
        {withinBudget
          ? `Within PRD latency budget (< 2 s CPU, incl. Grad-CAM)`
          : `Over PRD latency budget: ${
              roundtripMs ?? result.latency_ms
            } ms ≥ 2000 ms`}
      </div>

      {result.low_confidence_explanation && (
        <div className="rounded-lg bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
          ⚠ Low-confidence explanation: most Grad-CAM activation falls outside
          the lung fields (PRD US-02). Treat the heatmap with caution.
        </div>
      )}

      <p className="text-xs leading-relaxed text-slate-500">{DISCLAIMER}</p>
    </div>
  );
}
