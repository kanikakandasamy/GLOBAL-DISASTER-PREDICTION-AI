import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  CloudRain,
  Flame,
  Globe2,
  Loader2,
  Radar,
  ShieldCheck,
  Sparkles,
  Waves,
} from "lucide-react";
import { assessBatchRisk, assessLiveRisk, extractApiErrorMessage, fetchLocations, fetchOverview } from "../lib/api";
import { HazardGaugeCard } from "../components/HazardGaugeCard";
import { ProvenanceBanner } from "../components/ProvenanceBanner";
import { RiskBadge } from "../components/RiskBadge";
import type { RiskAssessmentResponse } from "../types/api";

const BENCHMARK_CITIES = ["Patna_IN", "Dhaka_BD", "London_UK", "Phoenix_US", "Tokyo_JP", "Manaus_BR"];

export function OverviewPage() {
  const queryClient = useQueryClient();
  const [selectedCity, setSelectedCity] = useState("Patna_IN");
  const [quickResult, setQuickResult] = useState<RiskAssessmentResponse | null>(null);
  const [scanProgress, setScanProgress] = useState<string | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  const { data: overview, isLoading: ovLoading } = useQuery({
    queryKey: ["overview"],
    queryFn: fetchOverview,
  });

  const { data: locationsData } = useQuery({
    queryKey: ["locations"],
    queryFn: () => fetchLocations(),
  });

  const quickAssess = useMutation({
    mutationFn: (locationId: string) => assessLiveRisk({ location_id: locationId, save_history: true }),
    onSuccess: (res) => {
      setQuickResult(res);
      queryClient.invalidateQueries({ queryKey: ["overview"] });
      queryClient.invalidateQueries({ queryKey: ["alerts"] });
      queryClient.invalidateQueries({ queryKey: ["history"] });
      queryClient.invalidateQueries({ queryKey: ["locations"] });
    },
  });

  const handleGlobalBenchmarkScan = async () => {
    setScanError(null);
    try {
      setScanProgress(`Scanning ${BENCHMARK_CITIES.length} benchmark stations (batched & cached)...`);
      const batch = await assessBatchRisk({ location_ids: BENCHMARK_CITIES, save_history: true });
      if (batch.results.length > 0) {
        setQuickResult(batch.results[batch.results.length - 1]);
      }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["overview"] }),
        queryClient.invalidateQueries({ queryKey: ["alerts"] }),
        queryClient.invalidateQueries({ queryKey: ["history"] }),
        queryClient.invalidateQueries({ queryKey: ["locations"] }),
      ]);
      if (batch.failed_count > 0) {
        const rateNote = batch.rate_limited
          ? ` Open-Meteo rate limit active${batch.retry_after_seconds ? ` (~${Math.ceil(batch.retry_after_seconds)}s cooldown)` : ""}.`
          : "";
        setScanError(
          `Assessed ${batch.succeeded_count}/${batch.total_requested} benchmarks (${batch.failed_count} failed).${rateNote}`
        );
      }
    } catch (err) {
      setScanError(
        extractApiErrorMessage(err, "Benchmark batch scan failed due to upstream connectivity issues.")
      );
    } finally {
      setScanProgress(null);
    }
  };

  const chartData = (overview?.latest_assessments ?? [])
    .slice(0, 6)
    .reverse()
    .map((item) => {
      const base = item.location_name.split(",")[0].trim();
      return {
        name: base.length > 18 ? `${base.slice(0, 17)}…` : base,
        Flood: Number((item.flood_probability * 100).toFixed(1)),
        Rainfall: Number((item.rainfall_probability * 100).toFixed(1)),
        Heatwave: Number((item.heatwave_probability * 100).toFixed(1)),
      };
    });

  const kpis = [
    {
      label: "Monitored Global Cities",
      value: overview?.monitored_locations_count ?? 35,
      sub: `${overview?.geo_holdout_count ?? 6} spatial holdouts`,
      icon: Globe2,
      color: "text-sky-600 bg-sky-50",
    },
    {
      label: "Active Warning Alerts",
      value: overview?.active_alerts_count ?? 0,
      sub: `${overview?.critical_alerts_count ?? 0} critical severity`,
      icon: AlertTriangle,
      color: "text-orange-600 bg-orange-50",
    },
    {
      label: "Active Tropical Cyclones",
      value: overview?.active_cyclones_count ?? 0,
      sub: "GDACS + NASA EONET live",
      icon: Radar,
      color: "text-teal-600 bg-teal-50",
    },
    {
      label: "Assessments Logged",
      value: overview?.total_assessments_run ?? 0,
      sub:
        overview?.ml_mode === "trained_sklearn_models"
          ? "Trained Scikit-learn"
          : "Prototype Fallback",
      icon: Activity,
      color: "text-indigo-600 bg-indigo-50",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <section className="overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-sky-950 p-6 text-white shadow-md sm:p-8">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-3">
            <div className="inline-flex items-center gap-2 rounded-full bg-sky-500/15 px-3 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-400/30">
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>AI & Data Science Multi-Hazard Decision Support</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
              Global Disaster Prediction and Early Warning System
            </h1>
            <p className="text-sm leading-relaxed text-slate-300">
              Real-time meteorological ingestion paired with calibrated Scikit-learn risk models trained on
              2010–2025 ERA5 reanalysis, CEMS GloFAS river discharge, and NOAA GHCN-Daily cross-validated stations.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                to="/map"
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-sky-400"
              >
                <Globe2 className="h-4 w-4" />
                Open Interactive World Map
              </Link>
              <Link
                to="/predict"
                className="inline-flex items-center gap-1.5 rounded-lg bg-white/10 px-4 py-2 text-xs font-semibold text-white ring-1 ring-white/20 transition hover:bg-white/15"
              >
                <span>Launch Predictor Lab</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
              <button
                type="button"
                disabled={Boolean(scanProgress) || quickAssess.isPending}
                onClick={handleGlobalBenchmarkScan}
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-500/20 px-4 py-2 text-xs font-semibold text-teal-200 ring-1 ring-teal-400/30 transition hover:bg-teal-500/30 disabled:opacity-60"
              >
                {scanProgress ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>{scanProgress}</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>Live Scan 6 Global Benchmarks</span>
                  </>
                )}
              </button>
            </div>
            {scanError && <p className="text-xs text-rose-300">{scanError}</p>}
          </div>

          {/* Quick Live Assessment Launcher */}
          <div className="w-full rounded-xl border border-white/10 bg-white/5 p-4 backdrop-blur lg:w-96">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
              Instant Live Station Assessment
            </h2>
            <p className="mt-1 text-xs text-slate-300">
              Pull live Open-Meteo Forecast + GloFAS discharge and score all 3 hazard models.
            </p>
            <div className="mt-3 flex flex-col gap-2 sm:flex-row">
              <select
                value={selectedCity}
                onChange={(e) => setSelectedCity(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-white focus:border-sky-400 focus:outline-none"
                aria-label="Select monitoring station"
              >
                {(locationsData?.locations ?? []).map((loc) => (
                  <option key={loc.location_id} value={loc.location_id}>
                    {loc.name}, {loc.country} ({loc.region})
                    {loc.geo_holdout ? " [Holdout]" : ""}
                  </option>
                ))}
                {!locationsData && <option value="Patna_IN">Patna, India</option>}
              </select>
              <button
                type="button"
                disabled={quickAssess.isPending || Boolean(scanProgress)}
                onClick={() => quickAssess.mutate(selectedCity)}
                className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
              >
                {quickAssess.isPending ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>Running...</span>
                  </>
                ) : (
                  <span>Assess Live</span>
                )}
              </button>
            </div>
            {quickAssess.isError && (
              <p className="mt-2 text-xs text-rose-300">
                {extractApiErrorMessage(
                  quickAssess.error,
                  "Upstream error fetching live telemetry. Ensure backend & network connectivity or retry."
                )}
              </p>
            )}
          </div>
        </div>
      </section>

      {/* KPI Strip */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map(({ label, value, sub, icon: Icon, color }) => (
          <div key={label} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">{label}</span>
              <span className={`flex h-8 w-8 items-center justify-center rounded-lg ${color}`}>
                <Icon className="h-4 w-4" />
              </span>
            </div>
            <div className="font-mono-num mt-2 text-2xl font-bold text-slate-900">
              {ovLoading ? "—" : value}
            </div>
            <div className="mt-1 text-xs text-slate-500">{sub}</div>
          </div>
        ))}
      </section>

      {/* Quick Live Result Showcase */}
      {quickResult && (
        <section className="space-y-4 rounded-2xl border border-sky-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                <h2 className="text-base font-bold text-slate-900">
                  Live Assessment: {quickResult.location_name}
                </h2>
                <RiskBadge level={quickResult.composite_risk_level} />
              </div>
              <p className="mt-0.5 text-xs text-slate-500">{quickResult.summary_advisory}</p>
            </div>
            <div className="font-mono-num text-right text-xs text-slate-600">
              <div>Composite Index: {quickResult.composite_risk_score_pct.toFixed(1)}%</div>
              <div>Ref Date (UTC): {quickResult.observation_timestamp ?? "N/A"}</div>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <HazardGaugeCard detail={quickResult.flood} />
            <HazardGaugeCard detail={quickResult.heavy_rainfall} />
            <HazardGaugeCard detail={quickResult.heatwave} />
          </div>

          <ProvenanceBanner
            sources={quickResult.sources}
            disclosures={quickResult.scientific_disclosures}
            mode={quickResult.mode}
          />
        </section>
      )}

      {/* Multi-Location Risk Comparison Chart */}
      {chartData.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Multi-Hazard Probability Comparison Across Recent Assessments (%)
              </h2>
              <p className="text-xs text-slate-500">
                Live database-backed comparison of Flood, Heavy Rainfall, and Heatwave probability scores
              </p>
            </div>
            <Link to="/map" className="text-xs font-medium text-sky-600 hover:text-sky-700">
              Explore All on Map →
            </Link>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#475569" }} />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "8px" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Flood" fill="#0284c7" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Rainfall" fill="#6366f1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Heatwave" fill="#f59e0b" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Four Hazard Pillars */}
      <section className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Link
          to="/predict?hazard=flood"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-sky-300 hover:shadow"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-50 text-sky-600">
            <Waves className="h-5 w-5" />
          </div>
          <h3 className="mt-3 text-sm font-semibold text-slate-900">Flood Risk Module →</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Evaluates 3d–14d cumulative rainfall, soil moisture saturation, and GloFAS river discharge
            anomalies against local 2010–2021 baselines.
          </p>
        </Link>

        <Link
          to="/predict?hazard=heavy_rainfall"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-indigo-300 hover:shadow"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
            <CloudRain className="h-5 w-5" />
          </div>
          <h3 className="mt-3 text-sm font-semibold text-slate-900">Heavy Rainfall Module →</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Strictly lagged day-t meteorology (humidity, 24h barometric pressure drop, wind gusts)
            forecasting next-24h threshold exceedance.
          </p>
        </Link>

        <Link
          to="/predict?hazard=heatwave"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-amber-300 hover:shadow"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-amber-50 text-amber-600">
            <Flame className="h-5 w-5" />
          </div>
          <h3 className="mt-3 text-sm font-semibold text-slate-900">Heatwave Module →</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Tracks day-of-year p90 daytime & p50 nighttime anomalies paired with trailing hot-day
            persistence runs to detect extreme heatwaves.
          </p>
        </Link>

        <Link
          to="/cyclones"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-teal-300 hover:shadow"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-50 text-teal-600">
            <Radar className="h-5 w-5" />
          </div>
          <h3 className="mt-3 text-sm font-semibold text-slate-900">Cyclone Monitoring →</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Streams official GDACS 7-day tropical cyclone RSS advisories and NASA EONET v3 satellite
            storm coordinates with live timestamps.
          </p>
        </Link>
      </section>

      {/* Recent Activity Snapshot */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Recent Risk Assessments</h2>
            <Link to="/alerts" className="text-xs font-medium text-sky-600 hover:text-sky-700">
              View All →
            </Link>
          </div>
          {overview && overview.latest_assessments.length > 0 ? (
            <div className="divide-y divide-slate-100">
              {overview.latest_assessments.slice(0, 6).map((item) => (
                <div key={item.id} className="flex items-center justify-between py-2.5 text-xs">
                  <div>
                    <div className="font-medium text-slate-800">{item.location_name}</div>
                    <div className="text-[11px] text-slate-400">
                      {item.mode === "scenario_simulation" ? "Scenario Simulation" : "Live Assessment"} •{" "}
                      {new Date(item.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono-num font-semibold text-slate-700">
                      {item.composite_risk_score.toFixed(1)}%
                    </span>
                    <RiskBadge level={item.composite_risk_level} size="xs" />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-6 text-center text-xs text-slate-400">
              No assessments logged yet. Click &ldquo;Assess Live&rdquo; or &ldquo;Live Scan 6 Global Benchmarks&rdquo; above to fetch real telemetry.
            </p>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Early Warning Alert Feed</h2>
            <Link to="/alerts" className="text-xs font-medium text-sky-600 hover:text-sky-700">
              Manage Alerts →
            </Link>
          </div>
          {overview && overview.recent_alerts.length > 0 ? (
            <div className="divide-y divide-slate-100">
              {overview.recent_alerts.slice(0, 6).map((alert) => (
                <div key={alert.id} className="py-2.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800">{alert.title}</span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                        alert.status === "active"
                          ? "bg-rose-100 text-rose-700"
                          : alert.status === "acknowledged"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {alert.status}
                    </span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">{alert.message}</p>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-6 text-center text-xs text-slate-400">
              No active high-severity alerts recorded yet. Alerts generate automatically when a live assessment crosses High or Critical thresholds.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
