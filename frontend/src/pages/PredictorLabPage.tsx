import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  CloudRain,
  DownloadCloud,
  Flame,
  FlaskConical,
  Layers,
  Loader2,
  Radio,
  SlidersHorizontal,
  Waves,
} from "lucide-react";
import { assessLiveRisk, extractApiErrorMessage, fetchLocations, simulateScenarioRisk } from "../lib/api";
import { HazardGaugeCard } from "../components/HazardGaugeCard";
import { ProvenanceBanner } from "../components/ProvenanceBanner";
import { RiskBadge } from "../components/RiskBadge";
import { WeatherHydrologyCharts } from "../components/WeatherHydrologyCharts";
import type { RiskAssessmentResponse, ScenarioSimulationRequest } from "../types/api";

type FocusHazard = "all" | "flood" | "heavy_rainfall" | "heatwave";

const INITIAL_SCENARIO: ScenarioSimulationRequest = {
  location_name: "Monsoon Flood Stress Scenario",
  latitude: 25.59,
  longitude: 85.14,
  elevation_m: 55,
  month: 7,
  temp_max_c: 34.0,
  temp_min_c: 26.5,
  apparent_temp_max_c: 41.0,
  temp_max_3d_mean_c: 33.8,
  temp_max_anomaly_vs_train_c: 1.5,
  rh_mean_pct: 88,
  rh_min_pct: 72,
  pressure_msl_mean_hpa: 1001,
  pressure_msl_min_hpa: 997,
  pressure_drop_24h_hpa: -4.2,
  wind_speed_max_kmh: 34,
  wind_gusts_max_kmh: 58,
  precip_1d_mm: 78,
  precip_3d_sum_mm: 175,
  precip_7d_sum_mm: 245,
  precip_14d_sum_mm: 320,
  precip_hours: 15,
  soil_moisture_0_7cm_mean: 0.44,
  soil_moisture_0_7cm_max: 0.47,
  river_discharge_m3s: 620,
  river_discharge_max_m3s: 680,
  river_discharge_3d_mean_m3s: 510,
  river_discharge_change_1d_m3s: 115,
  river_discharge_anomaly_ratio: 3.4,
  consecutive_hot_days_to_date: 0,
  hot_day_flag_obs: 0,
  regional_heavy_rain_threshold_mm: 35,
  heat_tmax_threshold_c: 37,
  heat_tmin_threshold_c: 26,
  save_history: false,
};

const SCENARIO_PRESETS: Record<string, Partial<ScenarioSimulationRequest>> = {
  monsoon: {
    location_name: "Monsoon Flood & Cloudburst Stress Scenario",
    month: 7,
    temp_max_c: 31,
    temp_min_c: 25,
    apparent_temp_max_c: 37,
    temp_max_3d_mean_c: 30.8,
    rh_mean_pct: 91,
    rh_min_pct: 76,
    pressure_msl_mean_hpa: 999,
    pressure_msl_min_hpa: 994,
    pressure_drop_24h_hpa: -5.5,
    wind_speed_max_kmh: 42,
    wind_gusts_max_kmh: 68,
    precip_1d_mm: 95,
    precip_3d_sum_mm: 210,
    precip_7d_sum_mm: 295,
    precip_14d_sum_mm: 390,
    precip_hours: 18,
    soil_moisture_0_7cm_mean: 0.46,
    soil_moisture_0_7cm_max: 0.49,
    river_discharge_anomaly_ratio: 4.2,
    river_discharge_change_1d_m3s: 145,
    consecutive_hot_days_to_date: 0,
    hot_day_flag_obs: 0,
  },
  heatwave: {
    location_name: "Urban Summer Heat Dome Scenario",
    month: 6,
    temp_max_c: 44.5,
    temp_min_c: 29.5,
    apparent_temp_max_c: 46.5,
    temp_max_3d_mean_c: 43.8,
    temp_max_anomaly_vs_train_c: 6.4,
    rh_mean_pct: 24,
    rh_min_pct: 14,
    pressure_msl_mean_hpa: 1014,
    pressure_msl_min_hpa: 1011,
    pressure_drop_24h_hpa: 0.5,
    wind_speed_max_kmh: 16,
    wind_gusts_max_kmh: 26,
    precip_1d_mm: 0,
    precip_3d_sum_mm: 0,
    precip_7d_sum_mm: 0,
    precip_14d_sum_mm: 2,
    precip_hours: 0,
    soil_moisture_0_7cm_mean: 0.08,
    soil_moisture_0_7cm_max: 0.09,
    river_discharge_anomaly_ratio: 0.7,
    river_discharge_change_1d_m3s: -2,
    consecutive_hot_days_to_date: 4,
    hot_day_flag_obs: 1,
    heat_tmax_threshold_c: 39,
    heat_tmin_threshold_c: 25,
  },
  calm: {
    location_name: "Calm Baseline Reference Scenario",
    month: 4,
    temp_max_c: 24,
    temp_min_c: 15,
    apparent_temp_max_c: 24,
    temp_max_3d_mean_c: 23.5,
    temp_max_anomaly_vs_train_c: 0.2,
    rh_mean_pct: 55,
    rh_min_pct: 38,
    pressure_msl_mean_hpa: 1016,
    pressure_msl_min_hpa: 1014,
    pressure_drop_24h_hpa: 0.2,
    wind_speed_max_kmh: 14,
    wind_gusts_max_kmh: 22,
    precip_1d_mm: 0.5,
    precip_3d_sum_mm: 2,
    precip_7d_sum_mm: 8,
    precip_14d_sum_mm: 18,
    precip_hours: 1,
    soil_moisture_0_7cm_mean: 0.21,
    soil_moisture_0_7cm_max: 0.23,
    river_discharge_anomaly_ratio: 1.0,
    river_discharge_change_1d_m3s: 0,
    consecutive_hot_days_to_date: 0,
    hot_day_flag_obs: 0,
    heat_tmax_threshold_c: 30,
    heat_tmin_threshold_c: 18,
  },
};

export function PredictorLabPage() {
  const [searchParams] = useSearchParams();
  const queryClient = useQueryClient();
  const [focusHazard, setFocusHazard] = useState<FocusHazard>("all");
  const [tab, setTab] = useState<"live" | "scenario">("live");
  const [locId, setLocId] = useState("Dhaka_BD");
  const [useCustomCoords, setUseCustomCoords] = useState(false);
  const [lat, setLat] = useState("23.8103");
  const [lon, setLon] = useState("90.4125");
  const [scenario, setScenario] = useState<ScenarioSimulationRequest>(INITIAL_SCENARIO);
  const [result, setResult] = useState<RiskAssessmentResponse | null>(null);

  useEffect(() => {
    const hParam = searchParams.get("hazard");
    if (hParam === "flood" || hParam === "heavy_rainfall" || hParam === "heatwave" || hParam === "all") {
      setFocusHazard(hParam);
    }
  }, [searchParams]);

  const { data: locData } = useQuery({
    queryKey: ["locations"],
    queryFn: () => fetchLocations(),
  });

  const liveMutation = useMutation({
    mutationFn: assessLiveRisk,
    onSuccess: (res) => {
      setResult(res);
      queryClient.invalidateQueries({ queryKey: ["overview"] });
      queryClient.invalidateQueries({ queryKey: ["alerts"] });
      queryClient.invalidateQueries({ queryKey: ["history"] });
      queryClient.invalidateQueries({ queryKey: ["locations"] });
    },
  });

  const simMutation = useMutation({
    mutationFn: simulateScenarioRisk,
    onSuccess: (res) => {
      setResult(res);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const handleRunLive = (e: React.FormEvent) => {
    e.preventDefault();
    if (useCustomCoords) {
      liveMutation.mutate({
        latitude: Number(lat),
        longitude: Number(lon),
        location_name: `Custom Point (${Number(lat).toFixed(2)}, ${Number(lon).toFixed(2)})`,
        save_history: true,
      });
    } else {
      liveMutation.mutate({ location_id: locId, save_history: true });
    }
  };

  const handleRunScenario = (e: React.FormEvent) => {
    e.preventDefault();
    simMutation.mutate(scenario);
  };

  const loadLiveIntoScenario = () => {
    if (!result || result.mode !== "live_assessment") return;
    const t = result.latest_telemetry;
    const n = (k: string, fallback: number) =>
      typeof t[k] === "number" ? Number(t[k]) : fallback;
    setScenario((prev) => ({
      ...prev,
      location_name: `What-If from ${result.location_name}`,
      latitude: result.latitude,
      longitude: result.longitude,
      elevation_m: result.elevation_m ?? prev.elevation_m,
      month: n("month", prev.month),
      temp_max_c: n("temp_max_c", prev.temp_max_c),
      temp_min_c: n("temp_min_c", prev.temp_min_c),
      apparent_temp_max_c: n("apparent_temp_max_c", prev.apparent_temp_max_c),
      temp_max_3d_mean_c: n("temp_max_3d_mean_c", prev.temp_max_3d_mean_c),
      rh_mean_pct: n("rh_mean_pct", prev.rh_mean_pct),
      rh_min_pct: n("rh_min_pct", prev.rh_min_pct),
      pressure_msl_mean_hpa: n("pressure_msl_mean_hpa", prev.pressure_msl_mean_hpa),
      pressure_msl_min_hpa: n("pressure_msl_min_hpa", prev.pressure_msl_min_hpa),
      pressure_drop_24h_hpa: n("pressure_drop_24h_hpa", prev.pressure_drop_24h_hpa),
      wind_speed_max_kmh: n("wind_speed_max_kmh", prev.wind_speed_max_kmh),
      wind_gusts_max_kmh: n("wind_gusts_max_kmh", prev.wind_gusts_max_kmh),
      precip_1d_mm: n("precip_1d_mm", prev.precip_1d_mm),
      precip_3d_sum_mm: n("precip_3d_sum_mm", prev.precip_3d_sum_mm),
      precip_7d_sum_mm: n("precip_7d_sum_mm", prev.precip_7d_sum_mm),
      precip_14d_sum_mm: n("precip_14d_sum_mm", prev.precip_14d_sum_mm),
      precip_hours: n("precipitation_hours", prev.precip_hours),
      soil_moisture_0_7cm_mean: n("soil_moisture_0_7cm_mean", prev.soil_moisture_0_7cm_mean),
      soil_moisture_0_7cm_max: n("soil_moisture_0_7cm_max", prev.soil_moisture_0_7cm_max),
      river_discharge_m3s: n("river_discharge_m3s", prev.river_discharge_m3s),
      river_discharge_max_m3s: n("river_discharge_max_m3s", prev.river_discharge_max_m3s),
      river_discharge_3d_mean_m3s: n("river_discharge_3d_mean_m3s", prev.river_discharge_3d_mean_m3s),
      river_discharge_change_1d_m3s: n("river_discharge_change_1d_m3s", prev.river_discharge_change_1d_m3s),
      river_discharge_anomaly_ratio: n("river_discharge_anomaly_ratio", prev.river_discharge_anomaly_ratio),
    }));
    setTab("scenario");
  };

  const applyPreset = (key: keyof typeof SCENARIO_PRESETS) => {
    setScenario((prev) => ({ ...prev, ...SCENARIO_PRESETS[key] }));
  };

  const isLoading = liveMutation.isPending || simMutation.isPending;
  const visibleCards = result
    ? [
        { key: "flood", detail: result.flood },
        { key: "heavy_rainfall", detail: result.heavy_rainfall },
        { key: "heatwave", detail: result.heatwave },
      ].filter((item) => focusHazard === "all" || item.key === focusHazard)
    : [];

  return (
    <div className="space-y-6">
      {/* Header & Hazard Focus Filter */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
              <SlidersHorizontal className="h-5 w-5 text-sky-600" />
              <span>Multi-Hazard Predictor Workbench</span>
            </h1>
            <p className="text-xs text-slate-500">
              Run real-time Open-Meteo & GloFAS inferences by station/coordinate or customize Flood, Heavy Rainfall, and Heatwave inputs interactively.
            </p>
          </div>

          <div className="inline-flex rounded-lg bg-slate-100 p-1 text-xs font-medium self-start">
            <button
              type="button"
              onClick={() => setTab("live")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                tab === "live" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Radio className="h-3.5 w-3.5 text-sky-600" />
              <span>Live Telemetry</span>
            </button>
            <button
              type="button"
              onClick={() => setTab("scenario")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 transition ${
                tab === "scenario" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5 text-purple-600" />
              <span>Custom What-If Inputs</span>
            </button>
          </div>
        </div>

        {/* Dedicated Module Selector Pills */}
        <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 text-xs">
          <span className="font-semibold text-slate-500 mr-1">Module Focus:</span>
          {[
            { key: "all", label: "All 3 Modules", icon: Layers },
            { key: "flood", label: "Flood Risk Module", icon: Waves },
            { key: "heavy_rainfall", label: "Heavy Rainfall Module", icon: CloudRain },
            { key: "heatwave", label: "Heatwave Module", icon: Flame },
          ].map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              type="button"
              onClick={() => setFocusHazard(key as FocusHazard)}
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-medium transition ${
                focusHazard === key
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Input Panel */}
      {tab === "live" ? (
        <form onSubmit={handleRunLive} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">Live Meteorological & Hydrological Query</h2>
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={useCustomCoords}
                onChange={(e) => setUseCustomCoords(e.target.checked)}
                className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
              />
              <span>Enter custom latitude / longitude</span>
            </label>
          </div>

          {!useCustomCoords ? (
            <div className="grid gap-4 sm:grid-cols-3">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Curated Global Station
                </label>
                <select
                  value={locId}
                  onChange={(e) => setLocId(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-sky-500 focus:outline-none"
                >
                  {(locData?.locations ?? []).map((loc) => (
                    <option key={loc.location_id} value={loc.location_id}>
                      {loc.name}, {loc.country} — {loc.climate_zone}
                      {loc.geo_holdout ? " (Geo-Holdout)" : ""}
                    </option>
                  ))}
                  {!locData && <option value="Dhaka_BD">Dhaka, Bangladesh</option>}
                </select>
              </div>
              <div className="flex items-end">
                <button
                  type="submit"
                  disabled={isLoading}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-60"
                >
                  {isLoading && <Loader2 className="h-4 w-4 animate-spin" />}
                  <span>Run Live Prediction</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="grid gap-4 sm:grid-cols-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Latitude (-90 to 90)</label>
                <input
                  type="number"
                  step="0.0001"
                  min={-90}
                  max={90}
                  required
                  value={lat}
                  onChange={(e) => setLat(e.target.value)}
                  className="font-mono-num w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Longitude (-180 to 180)</label>
                <input
                  type="number"
                  step="0.0001"
                  min={-180}
                  max={180}
                  required
                  value={lon}
                  onChange={(e) => setLon(e.target.value)}
                  className="font-mono-num w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div className="flex items-end">
                <button
                  type="submit"
                  disabled={isLoading}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-60"
                >
                  {isLoading && <Loader2 className="h-4 w-4 animate-spin" />}
                  <span>Assess Coordinate</span>
                </button>
              </div>
            </div>
          )}
        </form>
      ) : (
        <form onSubmit={handleRunScenario} className="space-y-4 rounded-xl border border-purple-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <span className="inline-flex items-center gap-1 rounded bg-purple-100 px-2 py-0.5 text-[11px] font-semibold text-purple-800">
                Scenario Simulation Mode — Custom Environmental Parameters Only
              </span>
              <h2 className="mt-1 text-sm font-semibold text-slate-900">
                Adjust Weather & Hydrological Inputs ({scenario.location_name})
              </h2>
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              <button
                type="button"
                onClick={() => applyPreset("monsoon")}
                className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 font-medium text-sky-700 hover:bg-sky-100"
              >
                Monsoon Flood Preset
              </button>
              <button
                type="button"
                onClick={() => applyPreset("heatwave")}
                className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 font-medium text-amber-800 hover:bg-amber-100"
              >
                Heat Dome Preset
              </button>
              <button
                type="button"
                onClick={() => applyPreset("calm")}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100"
              >
                Calm Baseline
              </button>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="text-xs">
              <span className="font-medium text-slate-700">24h Precip (mm): {scenario.precip_1d_mm}</span>
              <input
                type="range"
                min={0}
                max={250}
                step={1}
                value={scenario.precip_1d_mm}
                onChange={(e) => setScenario({ ...scenario, precip_1d_mm: Number(e.target.value) })}
                className="mt-1 w-full accent-sky-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">3-Day Precip (mm): {scenario.precip_3d_sum_mm}</span>
              <input
                type="range"
                min={0}
                max={450}
                step={2}
                value={scenario.precip_3d_sum_mm}
                onChange={(e) => setScenario({ ...scenario, precip_3d_sum_mm: Number(e.target.value) })}
                className="mt-1 w-full accent-sky-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">7-Day Precip (mm): {scenario.precip_7d_sum_mm}</span>
              <input
                type="range"
                min={0}
                max={600}
                step={5}
                value={scenario.precip_7d_sum_mm}
                onChange={(e) => setScenario({ ...scenario, precip_7d_sum_mm: Number(e.target.value) })}
                className="mt-1 w-full accent-sky-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">14-Day Precip (mm): {scenario.precip_14d_sum_mm}</span>
              <input
                type="range"
                min={0}
                max={800}
                step={5}
                value={scenario.precip_14d_sum_mm}
                onChange={(e) => setScenario({ ...scenario, precip_14d_sum_mm: Number(e.target.value) })}
                className="mt-1 w-full accent-sky-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">
                Soil Moisture (m³/m³): {scenario.soil_moisture_0_7cm_mean}
              </span>
              <input
                type="range"
                min={0.02}
                max={0.55}
                step={0.01}
                value={scenario.soil_moisture_0_7cm_mean}
                onChange={(e) =>
                  setScenario({
                    ...scenario,
                    soil_moisture_0_7cm_mean: Number(e.target.value),
                    soil_moisture_0_7cm_max: Math.min(0.6, Number(e.target.value) + 0.03),
                  })
                }
                className="mt-1 w-full accent-sky-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">
                Discharge Anomaly (x): {scenario.river_discharge_anomaly_ratio}x
              </span>
              <input
                type="range"
                min={0.2}
                max={12.0}
                step={0.1}
                value={scenario.river_discharge_anomaly_ratio}
                onChange={(e) =>
                  setScenario({ ...scenario, river_discharge_anomaly_ratio: Number(e.target.value) })
                }
                className="mt-1 w-full accent-teal-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">Mean RH (%): {scenario.rh_mean_pct}</span>
              <input
                type="range"
                min={10}
                max={100}
                step={1}
                value={scenario.rh_mean_pct}
                onChange={(e) => setScenario({ ...scenario, rh_mean_pct: Number(e.target.value) })}
                className="mt-1 w-full accent-indigo-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">24h Pressure Drop (hPa): {scenario.pressure_drop_24h_hpa}</span>
              <input
                type="range"
                min={-15}
                max={10}
                step={0.5}
                value={scenario.pressure_drop_24h_hpa}
                onChange={(e) => setScenario({ ...scenario, pressure_drop_24h_hpa: Number(e.target.value) })}
                className="mt-1 w-full accent-indigo-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">Wind Gusts (km/h): {scenario.wind_gusts_max_kmh}</span>
              <input
                type="range"
                min={5}
                max={150}
                step={2}
                value={scenario.wind_gusts_max_kmh}
                onChange={(e) => setScenario({ ...scenario, wind_gusts_max_kmh: Number(e.target.value) })}
                className="mt-1 w-full accent-indigo-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">Daily Tmax (°C): {scenario.temp_max_c}</span>
              <input
                type="range"
                min={-10}
                max={52}
                step={0.5}
                value={scenario.temp_max_c}
                onChange={(e) =>
                  setScenario({
                    ...scenario,
                    temp_max_c: Number(e.target.value),
                    apparent_temp_max_c: Number(e.target.value) + 2.0,
                    temp_max_3d_mean_c: Number(e.target.value) - 0.5,
                  })
                }
                className="mt-1 w-full accent-amber-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">Daily Tmin (°C): {scenario.temp_min_c}</span>
              <input
                type="range"
                min={-15}
                max={38}
                step={0.5}
                value={scenario.temp_min_c}
                onChange={(e) => setScenario({ ...scenario, temp_min_c: Number(e.target.value) })}
                className="mt-1 w-full accent-amber-600"
              />
            </label>
            <label className="text-xs">
              <span className="font-medium text-slate-700">
                Consecutive Hot Days: {scenario.consecutive_hot_days_to_date}
              </span>
              <input
                type="range"
                min={0}
                max={14}
                step={1}
                value={scenario.consecutive_hot_days_to_date}
                onChange={(e) => {
                  const days = Number(e.target.value);
                  setScenario({
                    ...scenario,
                    consecutive_hot_days_to_date: days,
                    hot_day_flag_obs: days > 0 ? 1 : 0,
                  });
                }}
                className="mt-1 w-full accent-amber-600"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={scenario.save_history}
                onChange={(e) => setScenario({ ...scenario, save_history: e.target.checked })}
                className="rounded border-slate-300 text-purple-600"
              />
              <span>Log scenario run to prediction history (marked simulation)</span>
            </label>
            <button
              type="submit"
              disabled={isLoading}
              className="inline-flex items-center gap-2 rounded-lg bg-purple-600 px-5 py-2 text-sm font-semibold text-white transition hover:bg-purple-500 disabled:opacity-60"
            >
              {isLoading && <Loader2 className="h-4 w-4 animate-spin" />}
              <span>Predict Custom Scenario Risk</span>
            </button>
          </div>
        </form>
      )}

      {(liveMutation.isError || simMutation.isError) && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>
            {extractApiErrorMessage(
              liveMutation.error ?? simMutation.error,
              "Prediction request failed. Check coordinates or backend connectivity and retry."
            )}
          </span>
        </div>
      )}

      {result && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-bold text-slate-900">{result.location_name}</h2>
                <RiskBadge level={result.composite_risk_level} size="md" />
                {result.mode === "scenario_simulation" && (
                  <span className="rounded-full bg-purple-100 px-2.5 py-0.5 text-xs font-semibold text-purple-800">
                    Simulation
                  </span>
                )}
              </div>
              <p className="mt-1 text-xs text-slate-600">{result.summary_advisory}</p>
            </div>
            <div className="flex items-center gap-4">
              {result.mode === "live_assessment" && (
                <button
                  type="button"
                  onClick={loadLiveIntoScenario}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-purple-200 bg-purple-50 px-3 py-1.5 text-xs font-semibold text-purple-700 hover:bg-purple-100"
                >
                  <DownloadCloud className="h-3.5 w-3.5" />
                  <span>Load into What-If Editor</span>
                </button>
              )}
              <div className="text-right">
                <div className="text-xs text-slate-500">Composite Index</div>
                <div className="font-mono-num text-2xl font-bold text-slate-900">
                  {result.composite_risk_score_pct.toFixed(1)}%
                </div>
              </div>
            </div>
          </div>

          <div className={`grid gap-4 ${visibleCards.length === 1 ? "max-w-xl" : "lg:grid-cols-3"}`}>
            {visibleCards.map(({ key, detail }) => (
              <HazardGaugeCard key={key} detail={detail} />
            ))}
          </div>

          <WeatherHydrologyCharts
            series={result.daily_series}
            referenceDate={result.observation_timestamp}
          />

          <ProvenanceBanner
            sources={result.sources}
            disclosures={result.scientific_disclosures}
            mode={result.mode}
          />
        </div>
      )}
    </div>
  );
}
