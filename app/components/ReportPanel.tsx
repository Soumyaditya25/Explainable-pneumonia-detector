"use client";

import { useEffect, useState } from "react";
import { fetchReport, type ExplainResult, type ReportResult } from "@/lib/api";

export default function ReportPanel({ result }: { result: ExplainResult }) {
  const [report, setReport] = useState<ReportResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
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
      .then((r) => { if (!cancelled) setReport(r); })
      .catch((e) => { if (!cancelled) setError(e instanceof Error ? e.message : String(e)); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return (
    <section className="rounded-[26px] border border-[#dfe9e2] bg-white p-5 shadow-[0_18px_50px_-42px_rgba(24,59,41,0.38)] sm:p-6">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.17em] text-[#87948c]">Structured summary</p>
          <h3 className="mt-1 text-base font-semibold tracking-[-0.03em] text-[#234332]">Radiology report draft</h3>
        </div>
        <span className="rounded-full border border-[#e4e9e5] bg-[#f8faf8] px-2.5 py-1 text-[10px] font-medium text-[#687a6f]">
          {report?.model ? `LLM · ${report.model}` : "Report service"}
        </span>
      </div>

      {loading && <div className="rounded-2xl bg-[#f6f9f6] p-4 text-sm text-[#708177]" role="status">Generating a grounded report from the model result…</div>}
      {error && <p className="rounded-xl border border-[#f2d0c7] bg-[#fff7f4] px-3 py-2.5 text-sm text-[#9b4739]" role="alert">Report failed: {error}</p>}
      {report && (
        <>
          <p className="text-sm leading-7 text-[#40584a]" data-testid="report-text">{report.report}</p>
          <div className="mt-4 flex flex-wrap gap-2 text-[10px]">
            <span className="rounded-full bg-[#fff6e9] px-2.5 py-1 font-semibold text-[#936c2c]">AI-drafted · pending clinician review</span>
            <span className="rounded-full bg-[#f2f6f3] px-2.5 py-1 text-[#6e7e74]">Grounded in structured model fields</span>
            {report.stub && <span className="rounded-full bg-[#f2f6f3] px-2.5 py-1 text-[#6e7e74]">Template fallback · LLM unavailable or filtered</span>}
            {report.filtered && <span className="rounded-full bg-[#fff0ed] px-2.5 py-1 text-[#a65345]">Safety filter rejected LLM draft</span>}
          </div>
        </>
      )}
      <p className="mt-4 border-t border-[#edf1ed] pt-3 text-[10px] leading-5 text-[#89968e]">This draft supports review and must be checked by a qualified clinician.</p>
    </section>
  );
}
