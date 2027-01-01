import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DailyWeatherFloodPoint } from "../types/api";

export function WeatherHydrologyCharts({
  series,
  referenceDate,
}: {
  series: DailyWeatherFloodPoint[];
  referenceDate?: string | null;
}) {
  if (!series || series.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-500">
        No daily meteorological time series attached (scenario inputs use single-state simulation parameters).
      </div>
    );
  }

  const formatted = series.map((pt) => ({
    ...pt,
    shortDate: pt.date.slice(5),
  }));
  const refShort = referenceDate ? referenceDate.slice(5) : undefined;

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Precipitation & River Discharge (14d Recent + 7d Forecast)
            </h3>
            <p className="text-xs text-slate-500">
              Daily rainfall (mm) vs. GloFAS modeled river discharge (m³/s)
            </p>
          </div>
          {refShort && (
            <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
              Split @ {refShort}
            </span>
          )}
        </div>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={formatted} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="shortDate" tick={{ fontSize: 11, fill: "#64748b" }} />
              <YAxis yAxisId="rain" tick={{ fontSize: 11, fill: "#0284c7" }} />
              <YAxis yAxisId="flow" orientation="right" tick={{ fontSize: 11, fill: "#0f766e" }} />
              <Tooltip
                contentStyle={{ fontSize: "12px", borderRadius: "8px", borderColor: "#cbd5e1" }}
              />
              <Legend wrapperStyle={{ fontSize: "11px" }} />
              {refShort && (
                <ReferenceLine
                  x={refShort}
                  yAxisId="rain"
                  stroke="#64748b"
                  strokeDasharray="4 4"
                  label={{ value: "Today", position: "top", fontSize: 10, fill: "#475569" }}
                />
              )}
              <Bar
                yAxisId="rain"
                dataKey="precipitation_sum"
                name="Precipitation (mm)"
                fill="#38bdf8"
                radius={[3, 3, 0, 0]}
              />
              <Line
                yAxisId="flow"
                type="monotone"
                dataKey="river_discharge_m3s"
                name="River Discharge (m³/s)"
                stroke="#0f766e"
                strokeWidth={2}
                dot={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Temperature Extremes & Relative Humidity
            </h3>
            <p className="text-xs text-slate-500">
              Daily Tmax / Tmin (°C) paired with mean relative humidity (%)
            </p>
          </div>
        </div>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={formatted} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="shortDate" tick={{ fontSize: 11, fill: "#64748b" }} />
              <YAxis yAxisId="temp" tick={{ fontSize: 11, fill: "#d97706" }} />
              <YAxis yAxisId="rh" orientation="right" domain={[0, 100]} tick={{ fontSize: 11, fill: "#6366f1" }} />
              <Tooltip
                contentStyle={{ fontSize: "12px", borderRadius: "8px", borderColor: "#cbd5e1" }}
              />
              <Legend wrapperStyle={{ fontSize: "11px" }} />
              {refShort && (
                <ReferenceLine x={refShort} yAxisId="temp" stroke="#64748b" strokeDasharray="4 4" />
              )}
              <Area
                yAxisId="rh"
                type="monotone"
                dataKey="rh_mean_pct"
                name="Mean RH (%)"
                fill="#e0e7ff"
                stroke="#6366f1"
                strokeWidth={1.5}
              />
              <Line
                yAxisId="temp"
                type="monotone"
                dataKey="temperature_2m_max"
                name="Tmax (°C)"
                stroke="#ea580c"
                strokeWidth={2}
                dot={false}
              />
              <Line
                yAxisId="temp"
                type="monotone"
                dataKey="temperature_2m_min"
                name="Tmin (°C)"
                stroke="#0284c7"
                strokeWidth={2}
                dot={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
