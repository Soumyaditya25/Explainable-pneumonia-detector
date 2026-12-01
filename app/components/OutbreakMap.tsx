"use client";

import { useEffect, useState } from "react";
import { MapContainer, Marker, Popup, TileLayer, CircleMarker, Tooltip } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import L from "leaflet";
import {
  fetchClinics,
  fetchOutbreakMap,
  type ClinicFeature,
  type ClusterFeature,
} from "@/lib/api";

// Default Leaflet marker icons break under bundlers; point at CDN assets.
const icon = L.icon({
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
});

const CENTER: [number, number] = [14.6035, 120.9925]; // between the two hotspots

/**
 * US-03 / Feature 5: React-Leaflet outbreak map. Renders geocoded CLINICS
 * as markers and ST_ClusterDBSCAN cluster centroids as sized circles;
 * clusters below the k-anonymity threshold are suppressed server-side and
 * only counted in the legend.
 */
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
    return () => {
      cancelled = true;
    };
  }, []);

  if (status === "loading") {
    return (
      <div className="flex h-80 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-sm text-slate-400">
        <span className="animate-pulse">Loading outbreak map…</span>
      </div>
    );
  }

  if (status === "down") {
    return (
      <div className="flex h-80 items-center justify-center rounded-xl border border-slate-700 bg-slate-900 text-sm text-slate-400">
        Map unavailable — is the backend running?
      </div>
    );
  }

  const dbUp = Boolean(meta?.db);
  const suppressed = Number(meta?.suppressed ?? 0);
  const minCases = Number(meta?.min_cases ?? 5);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>
          📍 {clinics.length} clinics · {clusters.length} outbreak cluster
          {clusters.length === 1 ? "" : "s"}
          {suppressed > 0 && ` · ${suppressed} suppressed (< ${minCases} cases, k-anonymity)`}
        </span>
        <span className={dbUp ? "text-emerald-400" : "text-amber-400"}>
          {dbUp ? "PostGIS live" : "PostGIS offline — empty map"}
        </span>
      </div>
      <div className="overflow-hidden rounded-xl border border-slate-700">
        <MapContainer
          center={CENTER}
          zoom={13}
          className="h-80 w-full"
          scrollWheelZoom={false}
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          {clinics.map((f) => (
            <Marker
              key={f.properties.id}
              position={[f.geometry.coordinates[1], f.geometry.coordinates[0]]}
              icon={icon}
            >
              <Popup>
                <strong>{f.properties.name}</strong>
                <br />
                Reporting clinic #{f.properties.id}
              </Popup>
            </Marker>
          ))}
          {clusters.map((f) => {
            const [lon, lat] = f.geometry.coordinates;
            const n = f.properties.case_count;
            return (
              <CircleMarker
                key={`c-${f.properties.cluster_id}`}
                center={[lat, lon]}
                radius={8 + Math.min(n, 30) * 0.8}
                pathOptions={{
                  color: "#f87171",
                  fillColor: "#ef4444",
                  fillOpacity: 0.35,
                  weight: 2,
                }}
              >
                <Tooltip direction="top" opacity={0.9}>
                  <span>
                    cluster #{f.properties.cluster_id}: {n} pneumonia cases
                  </span>
                </Tooltip>
                <Popup>
                  <strong>Outbreak cluster #{f.properties.cluster_id}</strong>
                  <br />
                  {n} pneumonia-positive cases
                  <br />
                  <em>{f.properties.clinics}</em>
                </Popup>
              </CircleMarker>
            );
          })}
        </MapContainer>
      </div>
      <p className="text-[10px] text-slate-500">
        Cases are geocoded to their reporting clinic; clusters from
        ST_ClusterDBSCAN (eps {String(meta?.eps_m ?? 75)} m). No patient data shown.
      </p>
    </div>
  );
}
