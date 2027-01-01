import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, CheckCircle2, Database, Layers, ShieldAlert } from "lucide-react";
import { fetchModelsStatus } from "../lib/api";

interface SplitMetrics {
  rows?: number;
  positive_count?: number;
  positive_rate_pct?: number;
  roc_auc?: number | null;
  pr_auc?: number | null;
  f1?: number;
  precision?: number;
  recall?: number;
  brier_score?: number;
  log_loss?: number | null;
  confusion_matrix?: { tn: number; fp: number; fn: number; tp: number };
}

interface HazardReport {
  selected_model: string;
  base_estimator_name: string;
  decision_threshold: number;
  horizon_label: string;
  label_definition_note: string;
  feature_names: string[];
  feature_importances: Record<string, number>;
  candidate_comparison_on_val: Array<{
    model_name: string;
    val_pr_auc: number | null;
    val_roc_auc: number | null;
    val_brier_score: number;
  }>;
  split_metrics: Record<string, SplitMetrics>;
}

const SPLIT_DISPLAY = [
  { key: "train", label: "Train Baseline (Geo-Train, 2010–2021)" },
  { key: "val", label: "Validation Selection (Geo-Train, 2022–2023)" },
  { key: "test_temporal", label: "Temporal Holdout Test (Geo-Train, 2024–2025)" },
  { key: "test_geo_holdout_all", label: "Spatial Geo-Holdout (6 Unseen Cities, 2010–2025)" },
  { key: "test_geo_holdout_recent", label: "Strict Spatio-Temporal Test (6 Unseen Cities, 2024–2025)" },
];

export function ModelsDataPage() {
  const { data, isLoading } = useQuery({
    queryKey: ["models-status"],
    queryFn: fetchModelsStatus,
  });

  const hazards = (data?.hazards ?? {}) as Record<string, HazardReport>;
  const hazardKeys = Object.keys(hazards);
  const ghcnStations = ((data?.ghcn_cross_validation?.stations as Record<string, Record<string, number | null>>) ?? {});

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
              <BarChart3 className="h-5 w-5 text-sky-600" />
              <span>ML Governance, Validation Metrics & Dataset Provenance</span>
            </h1>
            <p className="text-xs text-slate-500">
              Chronological split isolation (2010–2021 / 2022–2023 / 2024–2025) and 6-city spatial holdouts with zero fabricated metrics.
            </p>
          </div>
          <span
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              data?.models_loaded ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"
            }`}
          >
            {data?.models_loaded ? "Trained Scikit-learn Artifacts Loaded" : "Awaiting Trained Artifacts"}
          </span>
        </div>
      </div>

      {/* Chronological & Spatial Protocol */}
      <div className="grid gap-4 md:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-sky-700">
            <Layers className="h-4 w-4" />
            <span>Chronological Splits</span>
          </div>
          <p className="mt-2 text-xs text-slate-600">
            <strong>Train & Baselines:</strong> 2010–2021
            <br />
            <strong>Validation:</strong> 2022–2023
            <br />
            <strong>Final Holdout Test:</strong> 2024–2025
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-teal-700">
            <CheckCircle2 className="h-4 w-4" />
            <span>Geographic Holdouts (6 Cities)</span>
          </div>
          <p className="mt-2 text-xs text-slate-600">
            Patna, Bangkok, Brazzaville, London, New York, and Manaus are excluded from model training and threshold selection.
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-indigo-700">
            <Database className="h-4 w-4" />
            <span>Leakage & Quality Guarantees</span>
          </div>
          <p className="mt-2 text-xs text-slate-600">
            Strictly lagged predictors, train-only quantile baselines, zero synthetic rows, and no silent zero imputation for missing gauge readings.
          </p>
        </div>
      </div>

      {isLoading && <div className="p-8 text-center text-sm text-slate-500">Loading model registry...</div>}

      {!isLoading && hazardKeys.length === 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-5 text-xs text-amber-900">
          Trained evaluation artifacts have not yet been published into <code>backend/app/ml_artifacts/</code>.
          Live predictions operate explicitly in labeled <strong>Prototype Fallback</strong> mode until <code>ml/src/train.py</code> completes.
        </div>
      )}

      {/* Per-Hazard Model Performance */}
      {hazardKeys.map((hKey) => {
        const rep = hazards[hKey];
        const impData = Object.entries(rep.feature_importances ?? {})
          .sort((a, b) => b[1] - a[1])
          .slice(0, 8)
          .map(([feature, imp]) => ({
            feature,
            importance_pct: Number((imp * 100).toFixed(2)),
          }));

        return (
          <section key={hKey} className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
              <div>
                <h2 className="text-base font-bold capitalize text-slate-900">
                  {hKey.replace("_", " ")} Module — {rep.selected_model}
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">{rep.label_definition_note}</p>
              </div>
              <div className="font-mono-num rounded-lg bg-slate-100 px-3 py-1.5 text-xs font-semibold text-slate-800">
                Threshold: {(rep.decision_threshold * 100).toFixed(1)}%
              </div>
            </div>

            <div className="grid gap-5 lg:grid-cols-12">
              {/* Metrics Table */}
              <div className="overflow-x-auto lg:col-span-7">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                    <tr>
                      <th className="px-3 py-2">Evaluation Split</th>
                      <th className="px-3 py-2">Rows</th>
                      <th className="px-3 py-2">Pos %</th>
                      <th className="px-3 py-2">ROC-AUC</th>
                      <th className="px-3 py-2">PR-AUC</th>
                      <th className="px-3 py-2">F1</th>
                      <th className="px-3 py-2">Brier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono-num">
                    {SPLIT_DISPLAY.map(({ key, label }) => {
                      const m = rep.split_metrics?.[key];
                      if (!m || !m.rows) return null;
                      return (
                        <tr key={key}>
                          <td className="font-sans px-3 py-2 font-medium text-slate-800">{label}</td>
                          <td className="px-3 py-2">{m.rows.toLocaleString()}</td>
                          <td className="px-3 py-2">{m.positive_rate_pct?.toFixed(2)}%</td>
                          <td className="px-3 py-2">{m.roc_auc !== null && m.roc_auc !== undefined ? m.roc_auc.toFixed(3) : "—"}</td>
                          <td className="px-3 py-2 font-semibold text-sky-700">
                            {m.pr_auc !== null && m.pr_auc !== undefined ? m.pr_auc.toFixed(3) : "—"}
                          </td>
                          <td className="px-3 py-2">{m.f1?.toFixed(3) ?? "—"}</td>
                          <td className="px-3 py-2">{m.brier_score?.toFixed(4) ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>

                {/* Validation Model Comparison */}
                {rep.candidate_comparison_on_val && (
                  <div className="mt-4">
                    <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Validation Model Selection Leaderboard
                    </div>
                    <div className="grid gap-2 sm:grid-cols-3">
                      {rep.candidate_comparison_on_val.map((cand) => (
                        <div
                          key={cand.model_name}
                          className={`rounded-lg border p-2.5 text-xs ${
                            cand.model_name === rep.base_estimator_name
                              ? "border-sky-300 bg-sky-50/70"
                              : "border-slate-200 bg-slate-50/50"
                          }`}
                        >
                          <div className="font-semibold text-slate-800">{cand.model_name}</div>
                          <div className="font-mono-num mt-1 text-[11px] text-slate-600">
                            PR-AUC: {cand.val_pr_auc?.toFixed(3) ?? "—"} | ROC: {cand.val_roc_auc?.toFixed(3) ?? "—"}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Permutation Feature Importance Chart */}
              <div className="rounded-lg border border-slate-100 bg-slate-50/60 p-3 lg:col-span-5">
                <div className="mb-2 text-xs font-semibold text-slate-700">
                  Permutation PR-AUC Feature Importance (%)
                </div>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={impData} layout="vertical" margin={{ left: 16, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={180}
                        tick={{ fontSize: 10, fill: "#334155" }}
                      />
                      <Tooltip contentStyle={{ fontSize: "11px", borderRadius: "8px" }} />
                      <Bar dataKey="importance_pct" name="Importance (%)" fill="#0284c7" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </section>
        );
      })}

      {/* NOAA GHCN Cross Validation */}
      {Object.keys(ghcnStations).length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">
            NOAA GHCN-Daily Gauge vs. Open-Meteo ERA5 Reanalysis Cross-Validation
          </h2>
          <p className="mb-3 text-xs text-slate-500">
            Real observation pairs verifying spatial reanalysis alignment and rainfall smoothing error.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">Location</th>
                  <th className="px-3 py-2">Tmax Pairs</th>
                  <th className="px-3 py-2">Tmax MAE (°C)</th>
                  <th className="px-3 py-2">Tmin MAE (°C)</th>
                  <th className="px-3 py-2">PRCP Pairs</th>
                  <th className="px-3 py-2">PRCP MAE (mm)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono-num">
                {Object.entries(ghcnStations).map(([locId, s]) => (
                  <tr key={locId}>
                    <td className="font-sans px-3 py-2 font-medium text-slate-800">{locId}</td>
                    <td className="px-3 py-2">{s.valid_tmax_pairs ?? 0}</td>
                    <td className="px-3 py-2">{s.tmax_mae_c ?? "—"}</td>
                    <td className="px-3 py-2">{s.tmin_mae_c ?? "—"}</td>
                    <td className="px-3 py-2">{s.valid_prcp_pairs ?? 0}</td>
                    <td className="px-3 py-2">{s.prcp_mae_mm ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Limitations & Attributions */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-5 text-xs text-amber-950">
          <div className="flex items-center gap-2 font-semibold">
            <ShieldAlert className="h-4 w-4 text-amber-700" />
            <span>Methodological Limitations</span>
          </div>
          <ul className="mt-2.5 list-disc space-y-1.5 pl-4">
            {(data?.limitations_and_disclosures ?? []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 text-xs text-slate-600 shadow-sm">
          <div className="font-semibold text-slate-900">Data Source Attributions & Licensing</div>
          <dl className="mt-2.5 space-y-2">
            {Object.entries(data?.attributions ?? {}).map(([k, v]) => (
              <div key={k}>
                <dt className="font-semibold uppercase text-slate-800">{k.replace("_", " ")}</dt>
                <dd className="text-slate-500">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </div>
  );
}
