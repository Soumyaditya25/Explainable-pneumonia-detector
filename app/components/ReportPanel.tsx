"use client";

import { useEffect, useState } from "react";
import { fetchReport, type ExplainResult, type ReportResult } from "@/lib/api";

/**
 * US-02: an LLM-generated report paragraph accompanies the heatmap,
 * clearly labeled as AI-drafted and pending clinician review.
 * Generated only from the CNN's structured fields (label, confidence,
 * lung zone) — never from raw pixels (PRD Feature 4 / TEST-08).
 */
export default function ReportPanel({ result }: { result: ExplainResult }) {
  const [report, setReport] = useState<ReportResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // Reset the panel when a NEW prediction arrives (React's "adjust state
  // during render" pattern — setState here must not live in an effect).
  const key = `${result.label}|${result.confidence}|${result.lung_zone.label}`;
  const [prevKey, setPrevKey] = useState(key);
  if (key !== prevKey) {
    setPrevKey(key);
    setReport(null);
    setError(null);
    setLoading(true);
  }

  useEffect(() => {
    let cancelled = false;
    fetchReport(result)
      .then((r) => {
        if (!cancelled) setReport(r);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-900 p-5">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">
          Radiology report
        </h2>
        <span className="rounded-full bg-violet-500/20 px-2 py-0.5 text-[10px] font-medium text-violet-300">
          {report?.model ? `LLM · ${report.model}` : "LLM"}
        </span>
      </div>

      {loading && (
        <p className="animate-pulse text-sm text-slate-400">
          Generating grounded report…
        </p>
      )}

      {error && (
        <p className="text-sm text-red-300" role="alert">
          Report failed: {error}
        </p>
      )}

      {report && (
        <>
          <p className="text-sm leading-relaxed text-slate-200" data-testid="report-text">
            {report.report}
          </p>
          <div className="mt-3 flex flex-wrap gap-2 text-[10px]">
            <span className="rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-300">
              AI-drafted · pending clinician review
            </span>
            <span className="rounded bg-slate-700/60 px-1.5 py-0.5 text-slate-300">
              grounded in structured CNN fields only
            </span>
            {report.stub && (
              <span className="rounded bg-slate-700/60 px-1.5 py-0.5 text-slate-300">
                template fallback (LLM unavailable or filtered)
              </span>
            )}
            {report.filtered && (
              <span className="rounded bg-red-500/10 px-1.5 py-0.5 text-red-300">
                TEST-08 filter rejected LLM draft
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}
