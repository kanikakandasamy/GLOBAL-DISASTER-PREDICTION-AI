import { CloudRain, Flame, Waves } from "lucide-react";
import type { HazardPredictionDetail } from "../types/api";
import { ProbabilityBar, RiskBadge } from "./RiskBadge";

const HAZARD_META: Record<
  string,
  { title: string; subtitle: string; icon: typeof Waves; accent: string }
> = {
  flood: {
    title: "Flood Risk Assessment",
    subtitle: "Hydrological discharge & catchment saturation",
    icon: Waves,
    accent: "text-sky-600 bg-sky-50 ring-sky-200",
  },
  heavy_rainfall: {
    title: "Heavy Rainfall Risk",
    subtitle: "Next-24h extreme precipitation likelihood",
    icon: CloudRain,
    accent: "text-indigo-600 bg-indigo-50 ring-indigo-200",
  },
  heatwave: {
    title: "Heatwave Risk Assessment",
    subtitle: "Multi-day thermal persistence & anomaly",
    icon: Flame,
    accent: "text-amber-600 bg-amber-50 ring-amber-200",
  },
};

export function HazardGaugeCard({ detail }: { detail: HazardPredictionDetail }) {
  const meta = HAZARD_META[detail.hazard_type] ?? HAZARD_META.flood;
  const Icon = meta.icon;

  return (
    <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-slate-300">
      <div>
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ring-1 ${meta.accent}`}>
              <Icon className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">{meta.title}</h3>
              <p className="text-xs text-slate-500">{meta.subtitle}</p>
            </div>
          </div>
          <RiskBadge level={detail.risk_level} />
        </div>

        <div className="mt-4">
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="font-mono-num text-2xl font-bold text-slate-900">
              {detail.risk_score_pct.toFixed(1)}%
            </span>
            <span className="text-xs text-slate-500">
              Threshold:{" "}
              <span className="font-mono-num font-medium text-slate-700">
                {(detail.decision_threshold * 100).toFixed(0)}%
              </span>
            </span>
          </div>
          <ProbabilityBar
            probability={detail.probability}
            level={detail.risk_level}
            threshold={detail.decision_threshold}
          />
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px]">
          <span
            className={`rounded px-2 py-0.5 font-medium ${
              detail.is_prototype
                ? "bg-amber-100 text-amber-900"
                : "bg-slate-100 text-slate-700"
            }`}
          >
            {detail.is_prototype ? "Prototype Fallback" : detail.model_name}
          </span>
          <span className="rounded bg-slate-100 px-2 py-0.5 text-slate-600">
            {detail.horizon_label}
          </span>
        </div>

        {detail.top_drivers.length > 0 && (
          <div className="mt-4 space-y-2 border-t border-slate-100 pt-3">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Key Meteorological Drivers
            </p>
            {detail.top_drivers.map((drv) => (
              <div key={drv.feature} className="flex items-center justify-between text-xs">
                <span className="truncate pr-2 text-slate-600">{drv.label}</span>
                <span className="font-mono-num shrink-0 font-medium text-slate-800">
                  {drv.value} {drv.unit}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {detail.label_definition_note && (
        <p className="mt-4 border-t border-slate-100 pt-2.5 text-[11px] leading-relaxed text-slate-500">
          {detail.label_definition_note}
        </p>
      )}
    </div>
  );
}
