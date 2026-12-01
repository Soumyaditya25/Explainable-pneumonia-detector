"use client";

import { useEffect, useState } from "react";
import { MapContainer, Marker, Popup, TileLayer, CircleMarker, Tooltip } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import L from "leaflet";
import { fetchClinics, fetchOutbreakMap, type ClinicFeature, type ClusterFeature } from "@/lib/api";

const icon = L.icon({
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
});

const CENTER: [number, number] = [14.6035, 120.9925];

export default function OutbreakMap() {
  const [clinics, setClinics] = useState<ClinicFeature[]>([]);
  const [clusters, setClusters] = useState<ClusterFeature[]>([]);
  const [meta, setMeta] = useState<Record<string, unknown> | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "down">("loading");

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchClinics(), fetchOutbreakMap()])
      .then(([c, o]) => {
        if (cancelled) return;
        setClinics(c);
        setClusters(o.clusters);
        setMeta(o.properties);
        setStatus("ready");
      })
      .catch(() => !cancelled && setStatus("down"));
    return () => { cancelled = true; };
  }, []);

  const dbUp = Boolean(meta?.db);
  const suppressed = Number(meta?.suppressed ?? 0);
  const minCases = Number(meta?.min_cases ?? 5);

  if (status === "loading") {
    return <div className="flex min-h-64 items-center justify-center rounded-[26px] border border-[#dfe9e2] bg-white text-sm text-[#75877d]"><span className="animate-pulse">Loading regional data…</span></div>;
  }

  if (status === "down") {
    return (
      <div className="rounded-[26px] border border-[#f0dfbc] bg-[#fffaf0] p-5 sm:p-7" role="status">
        <p className="text-sm font-semibold text-[#785a29]">Regional data service unavailable</p>
        <p className="mt-1 text-sm leading-6 text-[#8a744d]">The map could not reach the backend. Start the API and reload to check clinic and cluster data.</p>
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-[26px] border border-[#dfe9e2] bg-white shadow-[0_18px_50px_-42px_rgba(24,59,41,0.38)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#e8eee9] px-5 py-4 sm:px-6">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.16em] text-[#87948c]">Clinic-level aggregation</p>
          <p className="mt-1 text-sm font-semibold text-[#365341]">{clinics.length} clinics · {clusters.length} outbreak cluster{clusters.length === 1 ? "" : "s"}{suppressed > 0 && ` · ${suppressed} suppressed (< ${minCases} cases)`}</p>
        </div>
        <span className={`rounded-full px-2.5 py-1 text-[10px] font-semibold ${dbUp ? "bg-[#edf8f0] text-[#287249]" : "bg-[#fff6e9] text-[#936c2c]"}`}>
          {dbUp ? "PostGIS connected" : "PostGIS not configured"}
        </span>
      </div>

      {dbUp ? (
        <div className="p-3 sm:p-4">
          <div className="overflow-hidden rounded-2xl border border-[#e3e9e4]">
            <MapContainer center={CENTER} zoom={13} className="h-80 w-full" scrollWheelZoom={false}>
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              {clinics.map((f) => (
                <Marker key={f.properties.id} position={[f.geometry.coordinates[1], f.geometry.coordinates[0]]} icon={icon}>
                  <Popup><strong>{f.properties.name}</strong><br />Reporting clinic #{f.properties.id}</Popup>
                </Marker>
              ))}
              {clusters.map((f) => {
                const [lon, lat] = f.geometry.coordinates;
                const n = f.properties.case_count;
                return (
                  <CircleMarker key={`c-${f.properties.cluster_id}`} center={[lat, lon]} radius={8 + Math.min(n, 30) * 0.8} pathOptions={{ color: "#f87171", fillColor: "#ef4444", fillOpacity: 0.35, weight: 2 }}>
                    <Tooltip direction="top" opacity={0.9}>cluster #{f.properties.cluster_id}: {n} pneumonia cases</Tooltip>
                    <Popup><strong>Outbreak cluster #{f.properties.cluster_id}</strong><br />{n} pneumonia-positive cases<br /><em>{f.properties.clinics}</em></Popup>
                  </CircleMarker>
                );
              })}
            </MapContainer>
          </div>
          <p className="mt-3 px-1 text-[10px] leading-5 text-[#89968e]">Cases are grouped by reporting clinic using ST_ClusterDBSCAN (eps {String(meta?.eps_m ?? 75)} m). Groups below k = {minCases} are suppressed for privacy. No patient locations are displayed.</p>
        </div>
      ) : (
        <div className="grid min-h-64 gap-5 bg-[radial-gradient(ellipse_at_82%_20%,rgba(219,239,224,0.7),transparent_45%),linear-gradient(135deg,#f8fbf8,#f1f6f2)] p-5 sm:grid-cols-[minmax(0,1fr)_240px] sm:items-center sm:p-7">
          <div>
            <div className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.17em] text-[#8c7a54]"><span className="h-2 w-2 rounded-full bg-[#d1a54e]" />Data connection needed</div>
            <h3 className="mt-3 max-w-lg text-xl font-semibold tracking-[-0.045em] text-[#294838]">See where cases are clustering</h3>
            <p className="mt-2 max-w-xl text-sm leading-6 text-[#718177]">This feature maps registered clinics and groups pneumonia-positive results into regional clusters. It needs a PostGIS database configured through <code className="rounded bg-white/80 px-1 py-0.5 text-xs text-[#53695b]">DATABASE_URL</code>. The current local session has no database connection, so the API returned no clinic or outbreak data.</p>
            <p className="mt-3 text-xs leading-5 text-[#87948c]">No sample markers are shown. Connect PostGIS and reload to display real aggregated data; groups under k = {minCases} are suppressed for privacy.</p>
          </div>
          <div className="relative mx-auto flex h-40 w-52 items-center justify-center sm:mx-0">
            <div className="absolute h-36 w-36 rounded-full border border-[#d5e3d8]" />
            <div className="absolute h-24 w-24 rounded-full border border-dashed border-[#c4d7c9]" />
            <div className="absolute h-12 w-12 rounded-full bg-[#e1efe4]" />
            <svg viewBox="0 0 40 40" className="relative h-8 w-8 text-[#45845c]" fill="none" aria-hidden="true"><path d="M20 36s12-11.2 12-21a12 12 0 1 0-24 0c0 9.8 12 21 12 21Z" stroke="currentColor" strokeWidth="2"/><circle cx="20" cy="15" r="4" stroke="currentColor" strokeWidth="2"/></svg>
            <span className="absolute right-3 top-6 h-2.5 w-2.5 rounded-full bg-[#d4a84f] ring-4 ring-white/70" />
            <span className="absolute bottom-5 left-5 h-2 w-2 rounded-full bg-[#89b796]" />
          </div>
        </div>
      )}
    </div>
  );
}
