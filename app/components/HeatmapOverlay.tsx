"use client";

import { useState } from "react";

/**
 * Original X-ray with the Grad-CAM heatmap layered on top and a
 * toggleable opacity slider (PRD: "heatmap overlay is rendered alongside the
 * original image with a toggleable opacity slider").
 * opacity = 0 hides the heatmap entirely — the slider doubles as the toggle.
 */
export default function HeatmapOverlay({
  originalSrc,
  heatmapBase64,
}: {
  originalSrc: string;
  heatmapBase64: string;
}) {
  const [opacity, setOpacity] = useState(60);

  return (
    <div className="space-y-3">
      <div className="relative aspect-square overflow-hidden rounded-xl border border-slate-700 bg-black">
        <img
          src={originalSrc}
          alt="Uploaded chest X-ray"
          className="absolute inset-0 h-full w-full object-contain"
        />
        <img
          src={`data:image/png;base64,${heatmapBase64}`}
          alt="Grad-CAM heatmap overlay"
          style={{ opacity: opacity / 100 }}
          className="absolute inset-0 h-full w-full object-contain"
        />
        {opacity === 0 && (
          <span className="absolute left-2 top-2 rounded bg-slate-900/80 px-2 py-1 text-xs text-slate-300">
            heatmap hidden — drag the slider to show it
          </span>
        )}
      </div>

      <label className="block text-sm text-slate-300">
        <span className="flex items-center justify-between">
          <span>Heatmap opacity</span>
          <span className="font-mono text-slate-100">{opacity}%</span>
        </span>
        <input
          type="range"
          min={0}
          max={100}
          step={5}
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="mt-2 w-full accent-emerald-500"
          aria-label="Heatmap opacity"
        />
      </label>
    </div>
  );
}
