import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, CheckCheck, Clock, ShieldCheck } from "lucide-react";
import { fetchAlerts, fetchPredictionHistory, updateAlertStatus } from "../lib/api";
import { RiskBadge } from "../components/RiskBadge";
import type { AlertStatus } from "../types/api";

export function AlertsHistoryPage() {
  const queryClient = useQueryClient();
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [hazardFilter, setHazardFilter] = useState<string>("");
  const [noteText, setNoteText] = useState<Record<number, string>>({});

  const { data: alertsData } = useQuery({
    queryKey: ["alerts", statusFilter, hazardFilter],
    queryFn: () =>
      fetchAlerts({
        status: statusFilter || undefined,
        hazard_type: hazardFilter || undefined,
      }),
  });

  const { data: historyData } = useQuery({
    queryKey: ["history"],
    queryFn: () => fetchPredictionHistory(50),
  });

  const updateAlert = useMutation({
    mutationFn: ({ id, status, note }: { id: number; status: AlertStatus; note?: string }) =>
      updateAlertStatus(id, status, note),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["alerts"] });
      queryClient.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const tierCounts = ["Low", "Moderate", "High", "Critical"].map((tier) => ({
    tier,
    count: (historyData?.items ?? []).filter((x) => x.composite_risk_level === tier).length,
  }));

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
          <AlertTriangle className="h-5 w-5 text-orange-600" />
          <span>Early Warning Alert Console & Assessment History</span>
        </h1>
        <p className="text-xs text-slate-500">
          Manage project-model high-severity advisories and inspect persisted live predictions stored in PostgreSQL / SQLite.
        </p>
      </div>

      {/* Alert Summary + Distribution Chart */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="grid gap-4 sm:grid-cols-2 lg:col-span-5">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="text-xs text-slate-500">Active Alerts</div>
            <div className="font-mono-num mt-1 text-2xl font-bold text-rose-600">
              {alertsData?.active_count ?? 0}
            </div>
            <div className="mt-1 text-xs text-slate-500">
              {alertsData?.critical_active_count ?? 0} Critical • {alertsData?.high_active_count ?? 0} High
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="text-xs text-slate-500">Total Logged Assessments</div>
            <div className="font-mono-num mt-1 text-2xl font-bold text-slate-900">
              {historyData?.total_records ?? 0}
            </div>
            <div className="mt-1 text-xs text-slate-500">Persisted prediction audit trail</div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-7">
          <div className="mb-2 text-xs font-semibold text-slate-700">
            Assessment Risk Tier Distribution (Recent {historyData?.items.length ?? 0} Runs)
          </div>
          <div className="h-32 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={tierCounts}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="tier" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#475569" }} />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "8px" }} />
                <Bar dataKey="count" name="Assessments" fill="#0284c7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Alert Queue */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold text-slate-900">Early Warning Alert Queue</h2>
          <div className="flex flex-wrap gap-2 text-xs">
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5"
              aria-label="Filter by alert status"
            >
              <option value="">All Statuses</option>
              <option value="active">Active</option>
              <option value="acknowledged">Acknowledged</option>
              <option value="resolved">Resolved</option>
            </select>
            <select
              value={hazardFilter}
              onChange={(e) => setHazardFilter(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5"
              aria-label="Filter by hazard type"
            >
              <option value="">All Hazards</option>
              <option value="flood">Flood</option>
              <option value="heavy_rainfall">Heavy Rainfall</option>
              <option value="heatwave">Heatwave</option>
            </select>
          </div>
        </div>

        {alertsData && alertsData.alerts.length > 0 ? (
          <div className="space-y-3">
            {alertsData.alerts.map((alert) => (
              <div
                key={alert.id}
                className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                        alert.severity === "critical"
                          ? "bg-rose-100 text-rose-800"
                          : "bg-orange-100 text-orange-800"
                      }`}
                    >
                      {alert.severity}
                    </span>
                    <span className="font-bold text-slate-900">{alert.title}</span>
                    <span className="rounded bg-slate-200 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
                      {alert.status}
                    </span>
                  </div>
                  <p className="text-slate-600">{alert.message}</p>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" />
                      {new Date(alert.created_at).toLocaleString()}
                    </span>
                    <span>Source: {alert.source_name}</span>
                    {alert.is_experimental_project_advisory && (
                      <span className="font-medium text-amber-700">Experimental Project Advisory</span>
                    )}
                  </div>
                  {alert.acknowledged_note && (
                    <div className="text-[11px] italic text-slate-600">Note: {alert.acknowledged_note}</div>
                  )}
                </div>

                {alert.status !== "resolved" && (
                  <div className="flex shrink-0 flex-col gap-2 sm:items-end">
                    <input
                      type="text"
                      placeholder="Optional operator note..."
                      value={noteText[alert.id] ?? ""}
                      onChange={(e) => setNoteText({ ...noteText, [alert.id]: e.target.value })}
                      className="w-full rounded border border-slate-300 bg-white px-2.5 py-1 text-xs sm:w-48"
                    />
                    <div className="flex gap-2">
                      {alert.status === "active" && (
                        <button
                          type="button"
                          onClick={() =>
                            updateAlert.mutate({
                              id: alert.id,
                              status: "acknowledged",
                              note: noteText[alert.id],
                            })
                          }
                          className="inline-flex items-center gap-1 rounded bg-amber-500 px-2.5 py-1 font-semibold text-white hover:bg-amber-400"
                        >
                          <CheckCheck className="h-3 w-3" />
                          Acknowledge
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() =>
                          updateAlert.mutate({
                            id: alert.id,
                            status: "resolved",
                            note: noteText[alert.id],
                          })
                        }
                        className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 font-semibold text-white hover:bg-emerald-500"
                      >
                        <ShieldCheck className="h-3 w-3" />
                        Resolve
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="py-8 text-center text-xs text-slate-400">
            No alerts match the current filters. Run live assessments on high-risk stations to inspect automated alert triggers.
          </p>
        )}
      </section>

      {/* Assessment History Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">Prediction Audit History</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-4 py-3">Timestamp</th>
                <th className="px-4 py-3">Location</th>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Flood</th>
                <th className="px-4 py-3">Heavy Rain</th>
                <th className="px-4 py-3">Heatwave</th>
                <th className="px-4 py-3">Composite</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(historyData?.items ?? []).map((item) => (
                <tr key={item.id} className="hover:bg-slate-50/70">
                  <td className="font-mono-num whitespace-nowrap px-4 py-2.5 text-slate-500">
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5 font-medium text-slate-900">{item.location_name}</td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                        item.mode === "scenario_simulation"
                          ? "bg-purple-100 text-purple-800"
                          : "bg-sky-100 text-sky-800"
                      }`}
                    >
                      {item.mode === "scenario_simulation" ? "Simulation" : "Live"}
                    </span>
                  </td>
                  <td className="font-mono-num px-4 py-2.5">
                    {(item.flood_probability * 100).toFixed(1)}% ({item.flood_risk_level})
                  </td>
                  <td className="font-mono-num px-4 py-2.5">
                    {(item.rainfall_probability * 100).toFixed(1)}% ({item.rainfall_risk_level})
                  </td>
                  <td className="font-mono-num px-4 py-2.5">
                    {(item.heatwave_probability * 100).toFixed(1)}% ({item.heatwave_risk_level})
                  </td>
                  <td className="px-4 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="font-mono-num font-bold">{item.composite_risk_score.toFixed(1)}%</span>
                      <RiskBadge level={item.composite_risk_level} size="xs" />
                    </div>
                  </td>
                </tr>
              ))}
              {(!historyData || historyData.items.length === 0) && (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-slate-400">
                    No assessment records persisted yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
