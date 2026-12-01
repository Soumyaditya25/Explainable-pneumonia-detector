"use client";

import { useState } from "react";

export default function HeatmapOverlay({
  originalSrc,
  heatmapBase64,
}: {
  originalSrc: string;
  heatmapBase64: string;
}) {
  const [opacity, setOpacity] = useState(60);

  return (
    <section className="overflow-hidden rounded-[26px] border border-[#dfe9e2] bg-white p-4 shadow-[0_18px_50px_-42px_rgba(24,59,41,0.38)] sm:p-5">
      <div className="mb-4 flex items-center justify-between gap-3">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.17em] text-[#87948c]">Visual explanation</p>
          <h3 className="mt-1 text-base font-semibold tracking-[-0.03em] text-[#234332]">Grad-CAM attention map</h3>
        </div>
        <span className="rounded-full bg-[#edf7f0] px-2.5 py-1 text-[10px] font-semibold text-[#39724e]">Model attention</span>
      </div>

      <div className="relative aspect-square overflow-hidden rounded-2xl border border-[#dce5de] bg-[#101513]">
        <img src={originalSrc} alt="Uploaded chest X-ray" className="absolute inset-0 h-full w-full object-contain" />
        <img
          src={`data:image/png;base64,${heatmapBase64}`}
          alt="Grad-CAM heatmap overlay"
          style={{ opacity: opacity / 100 }}
          className="absolute inset-0 h-full w-full object-contain transition-opacity duration-150"
        />
        <span className="absolute left-3 top-3 rounded-full border border-white/15 bg-[#17231e]/80 px-2.5 py-1 text-[10px] font-medium text-white backdrop-blur">
          {opacity === 0 ? "X-ray only" : `Overlay ${opacity}%`}
        </span>
      </div>

      <label className="mt-4 block text-xs text-[#75857b]">
        <span className="flex items-center justify-between font-medium">
          <span>Heatmap opacity</span>
          <span className="font-mono text-[#385542]">{opacity}%</span>
        </span>
        <input
          type="range"
          min={0}
          max={100}
          step={5}
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="mt-2 w-full accent-[#27804f]"
          aria-label="Heatmap opacity"
        />
      </label>
      <p className="mt-2 text-[10px] leading-5 text-[#8a978f]">Highlighted regions show image features that influenced the model score; they are not a clinical finding.</p>
    </section>
  );
}
