import { useState } from "react";
import { CircleMarker, MapContainer, Polyline, Popup, TileLayer, useMapEvents } from "react-leaflet";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Crosshair, Globe2, Loader2, MapPin } from "lucide-react";
import { assessLiveRisk, extractApiErrorMessage, fetchLiveCyclones, fetchLocations } from "../lib/api";
import { HazardGaugeCard } from "../components/HazardGaugeCard";
import { ProvenanceBanner } from "../components/ProvenanceBanner";
import { RiskBadge, riskColorHex } from "../components/RiskBadge";
import { WeatherHydrologyCharts } from "../components/WeatherHydrologyCharts";
import type { MonitoredLocation, RiskAssessmentResponse } from "../types/api";

function MapClickHandler({ onSelectCoord }: { onSelectCoord: (lat: number, lon: number) => void }) {
  useMapEvents({
    click(e) {
      onSelectCoord(Number(e.latlng.lat.toFixed(4)), Number(e.latlng.lng.toFixed(4)));
    },
  });
  return null;
}

export function GlobalMapPage() {
  const queryClient = useQueryClient();
  const [regionFilter, setRegionFilter] = useState<string>("");
  const [selectedLoc, setSelectedLoc] = useState<MonitoredLocation | null>(null);
  const [clickedCoord, setClickedCoord] = useState<{ lat: number; lon: number } | null>(null);
  const [assessment, setAssessment] = useState<RiskAssessmentResponse | null>(null);

  const { data: locData } = useQuery({
    queryKey: ["locations", regionFilter],
    queryFn: () => fetchLocations(regionFilter || undefined),
  });

  const { data: cycloneData } = useQuery({
    queryKey: ["cyclones"],
    queryFn: () => fetchLiveCyclones(false),
  });

  const assessMutation = useMutation({
    mutationFn: assessLiveRisk,
    onSuccess: (res) => {
      setAssessment(res);
      queryClient.invalidateQueries({ queryKey: ["locations"] });
      queryClient.invalidateQueries({ queryKey: ["overview"] });
      queryClient.invalidateQueries({ queryKey: ["alerts"] });
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const handleStationAssess = (loc: MonitoredLocation) => {
    setSelectedLoc(loc);
    setClickedCoord(null);
    assessMutation.mutate({ location_id: loc.location_id, save_history: true });
  };

  const handleCoordAssess = (lat: number, lon: number) => {
    setSelectedLoc(null);
    setClickedCoord({ lat, lon });
    assessMutation.mutate({
      latitude: lat,
      longitude: lon,
      location_name: `Map Point (${lat.toFixed(2)}, ${lon.toFixed(2)})`,
      save_history: true,
    });
  };

  const stations = locData?.locations ?? [];
  const cyclones = cycloneData?.events ?? [];

  return (
    <div className="space-y-5">
      {/* Header & Controls */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <Globe2 className="h-5 w-5 text-sky-600" />
            <span>Interactive Global Multi-Hazard Map</span>
          </h1>
          <p className="text-xs text-slate-500">
            Click any curated monitoring station marker or click anywhere on the globe to query live Open-Meteo + GloFAS risk.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={regionFilter}
            onChange={(e) => setRegionFilter(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 focus:border-sky-500 focus:outline-none"
            aria-label="Filter by region"
          >
            <option value="">All Regions ({locData?.total_count ?? 35})</option>
            {(locData?.regions ?? []).map((reg) => (
              <option key={reg} value={reg}>
                {reg}
              </option>
            ))}
          </select>
          <select
            value={selectedLoc?.location_id ?? ""}
            onChange={(e) => {
              const found = stations.find((s) => s.location_id === e.target.value);
              if (found) handleStationAssess(found);
            }}
            className="rounded-lg border border-sky-300 bg-sky-50 px-3 py-1.5 text-xs font-medium text-sky-800 focus:border-sky-500 focus:outline-none"
            aria-label="Quick assess station"
          >
            <option value="">Jump to Station...</option>
            {stations.map((loc) => (
              <option key={loc.location_id} value={loc.location_id}>
                {loc.name}, {loc.country}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Map + Quick Inspector Grid */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5 text-xs text-slate-600">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-sky-600" /> Unassessed Station
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Low
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Moderate
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-orange-600" /> High
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-600" /> Critical
              </span>
            </div>
            <span className="text-[11px] text-slate-400">Basemap © OpenStreetMap contributors</span>
          </div>

          <div className="h-[460px] w-full">
            <MapContainer
              center={[20, 12]}
              zoom={2}
              minZoom={2}
              worldCopyJump={true}
              className="h-full w-full"
            >
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <MapClickHandler onSelectCoord={handleCoordAssess} />

              {stations.map((loc) => {
                const color = riskColorHex(loc.latest_assessment?.composite_risk_level);
                return (
                  <CircleMarker
                    key={loc.location_id}
                    center={[loc.latitude, loc.longitude]}
                    radius={loc.location_id === selectedLoc?.location_id ? 10 : 7}
                    pathOptions={{
                      color: loc.geo_holdout ? "#0f172a" : "#ffffff",
                      weight: loc.geo_holdout ? 2.5 : 1.5,
                      fillColor: color,
                      fillOpacity: 0.9,
                    }}
                  >
                    <Popup>
                      <div className="min-w-[180px] space-y-1.5 text-xs">
                        <div className="font-bold text-slate-900">
                          {loc.name}, {loc.country}
                        </div>
                        <div className="text-slate-500">{loc.climate_zone}</div>
                        <div className="font-mono-num text-[11px] text-slate-500">
                          {loc.latitude.toFixed(2)}°, {loc.longitude.toFixed(2)}°
                          {loc.geo_holdout ? " • Geo-Holdout Test Site" : ""}
                        </div>
                        {loc.latest_assessment && (
                          <div className="rounded bg-slate-50 p-1.5 text-[11px]">
                            Latest Risk: <strong>{loc.latest_assessment.composite_risk_level}</strong> (
                            {loc.latest_assessment.composite_risk_score.toFixed(1)}%)
                          </div>
                        )}
                        <button
                          type="button"
                          onClick={() => handleStationAssess(loc)}
                          className="mt-1 w-full rounded bg-sky-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
                        >
                          Run Live Risk Assessment
                        </button>
                      </div>
                    </Popup>
                  </CircleMarker>
                );
              })}

              {clickedCoord && (
                <CircleMarker
                  center={[clickedCoord.lat, clickedCoord.lon]}
                  radius={9}
                  pathOptions={{ color: "#0f172a", fillColor: "#7c3aed", fillOpacity: 0.85, weight: 2 }}
                >
                  <Popup>
                    <div className="text-xs">
                      Selected Point: {clickedCoord.lat.toFixed(3)}, {clickedCoord.lon.toFixed(3)}
                    </div>
                  </Popup>
                </CircleMarker>
              )}

              {cyclones.map((ev) => {
                const coords = ev.track_points.map((pt) => [pt.latitude, pt.longitude] as [number, number]);
                const isOpen = Boolean(ev.metadata?.is_open);
                return (
                  <div key={ev.event_id}>
                    {coords.length > 1 && (
                      <Polyline
                        positions={coords}
                        pathOptions={{
                          color: isOpen ? "#e11d48" : "#0d9488",
                          weight: isOpen ? 3 : 2,
                          dashArray: isOpen ? undefined : "4 4",
                        }}
                      />
                    )}
                    {ev.latitude !== null && ev.longitude !== null && (
                      <CircleMarker
                        center={[ev.latitude, ev.longitude]}
                        radius={8}
                        pathOptions={{
                          color: "#ffffff",
                          weight: 2,
                          fillColor: isOpen ? "#e11d48" : "#0d9488",
                          fillOpacity: 0.9,
                        }}
                      >
                        <Popup>
                          <div className="space-y-1 text-xs">
                            <div className="font-bold text-slate-900">{ev.title}</div>
                            <div className="text-slate-600">
                              {ev.source} • {ev.alert_level}
                            </div>
                            {ev.severity_summary && <div>{ev.severity_summary}</div>}
                          </div>
                        </Popup>
                      </CircleMarker>
                    )}
                  </div>
                );
              })}
            </MapContainer>
          </div>
        </div>

        {/* Right Side Inspector Panel */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-4">
          {assessMutation.isPending ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
              <Loader2 className="h-8 w-8 animate-spin text-sky-600" />
              <p className="mt-3 text-sm font-medium text-slate-700">
                Fetching Live Open-Meteo & GloFAS Data...
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Running Flood, Heavy Rainfall & Heatwave Scikit-learn pipelines
              </p>
            </div>
          ) : assessment ? (
            <div className="space-y-4">
              <div className="border-b border-slate-100 pb-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h2 className="text-base font-bold text-slate-900">{assessment.location_name}</h2>
                    <p className="font-mono-num text-xs text-slate-500">
                      {assessment.latitude.toFixed(3)}°, {assessment.longitude.toFixed(3)}° • Elev{" "}
                      {assessment.elevation_m ?? "—"} m
                    </p>
                  </div>
                  <RiskBadge level={assessment.composite_risk_level} size="md" />
                </div>
                <div className="mt-2 flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-xs">
                  <span className="font-medium text-slate-600">Composite Risk Score</span>
                  <span className="font-mono-num text-base font-bold text-slate-900">
                    {assessment.composite_risk_score_pct.toFixed(1)}%
                  </span>
                </div>
              </div>

              <div className="space-y-2.5 text-xs">
                {[assessment.flood, assessment.heavy_rainfall, assessment.heatwave].map((h) => (
                  <div
                    key={h.hazard_type}
                    className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2"
                  >
                    <div>
                      <div className="font-semibold capitalize text-slate-800">
                        {h.hazard_type.replace("_", " ")}
                      </div>
                      <div className="text-[11px] text-slate-500">{h.horizon_label}</div>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono-num font-bold text-slate-900">
                        {h.risk_score_pct.toFixed(1)}%
                      </span>
                      <RiskBadge level={h.risk_level} size="xs" />
                    </div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-2 border-t border-slate-100 pt-3 text-xs">
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="text-[11px] text-slate-500">24h Precip</div>
                  <div className="font-mono-num font-semibold text-slate-900">
                    {String(assessment.latest_telemetry.precip_1d_mm ?? "—")} mm
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="text-[11px] text-slate-500">GloFAS Discharge</div>
                  <div className="font-mono-num font-semibold text-slate-900">
                    {String(assessment.latest_telemetry.river_discharge_m3s ?? "—")} m³/s
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="text-[11px] text-slate-500">Daily Tmax / Tmin</div>
                  <div className="font-mono-num font-semibold text-slate-900">
                    {String(assessment.latest_telemetry.temp_max_c ?? "—")} /{" "}
                    {String(assessment.latest_telemetry.temp_min_c ?? "—")} °C
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="text-[11px] text-slate-500">Soil Moisture</div>
                  <div className="font-mono-num font-semibold text-slate-900">
                    {String(assessment.latest_telemetry.soil_moisture_0_7cm_mean ?? "—")} m³/m³
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center space-y-3 py-10 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-sky-50 text-sky-600">
                <Crosshair className="h-6 w-6" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-slate-900">Select Station or Map Point</h3>
                <p className="text-xs text-slate-500">
                  Click any circle marker on the world map—or click anywhere on land/coast—to inspect live conditions and hazard probabilities.
                </p>
              </div>
              <button
                type="button"
                onClick={() => stations[0] && handleStationAssess(stations[0])}
                disabled={stations.length === 0}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                <MapPin className="h-3.5 w-3.5" />
                <span>Sample: Assess {stations[0]?.name ?? "Patna"}</span>
              </button>
            </div>
          )}

          {assessMutation.isError && (
            <div className="mt-3 rounded-lg bg-rose-50 p-3 text-xs text-rose-700">
              {extractApiErrorMessage(
                assessMutation.error,
                "Failed to retrieve live telemetry for this coordinate. Please try another land coordinate or retry shortly."
              )}
            </div>
          )}
        </div>
      </div>

      {/* Detailed Cards & Time-Series Below Map */}
      {assessment && (
        <div className="space-y-5">
          <div className="grid gap-4 lg:grid-cols-3">
            <HazardGaugeCard detail={assessment.flood} />
            <HazardGaugeCard detail={assessment.heavy_rainfall} />
            <HazardGaugeCard detail={assessment.heatwave} />
          </div>
          <WeatherHydrologyCharts
            series={assessment.daily_series}
            referenceDate={assessment.observation_timestamp}
          />
          <ProvenanceBanner
            sources={assessment.sources}
            disclosures={assessment.scientific_disclosures}
            mode={assessment.mode}
          />
        </div>
      )}
    </div>
  );
}
