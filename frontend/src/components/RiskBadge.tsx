import type { RiskLevel } from "../types/api";

const RISK_STYLES: Record<RiskLevel, string> = {
  Low: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-600/20",
  Moderate: "bg-amber-50 text-amber-800 ring-1 ring-amber-600/25",
  High: "bg-orange-50 text-orange-800 ring-1 ring-orange-600/30",
  Critical: "bg-rose-50 text-rose-800 ring-1 ring-rose-600/35",
};

const BAR_COLORS: Record<RiskLevel, string> = {
  Low: "bg-emerald-500",
  Moderate: "bg-amber-500",
  High: "bg-orange-500",
  Critical: "bg-rose-600",
};

export function riskColorHex(level?: RiskLevel | string | null): string {
  switch (level) {
    case "Critical":
      return "#e11d48";
    case "High":
      return "#ea580c";
    case "Moderate":
      return "#d97706";
    case "Low":
      return "#10b981";
    default:
      return "#0284c7";
  }
}

export function RiskBadge({ level, size = "sm" }: { level: RiskLevel; size?: "xs" | "sm" | "md" }) {
  const sizeCls =
    size === "xs"
      ? "px-2 py-0.5 text-[11px]"
      : size === "md"
      ? "px-3 py-1 text-sm"
      : "px-2.5 py-0.5 text-xs";
  return (
    <span className={`inline-flex items-center rounded-full font-semibold ${sizeCls} ${RISK_STYLES[level]}`}>
      {level}
    </span>
  );
}

export function ProbabilityBar({
  probability,
  level,
  threshold,
}: {
  probability: number;
  level: RiskLevel;
  threshold?: number;
}) {
  const pct = Math.max(0, Math.min(100, probability * 100));
  const thrPct = threshold !== undefined ? Math.max(0, Math.min(100, threshold * 100)) : undefined;

  return (
    <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-100 ring-1 ring-slate-200/80">
      <div
        className={`h-full rounded-full transition-all duration-500 ${BAR_COLORS[level]}`}
        style={{ width: `${pct}%` }}
      />
      {thrPct !== undefined && (
        <div
          title={`Model high-alert decision threshold: ${thrPct.toFixed(0)}%`}
          className="absolute inset-y-0 w-0.5 bg-slate-800/80"
          style={{ left: `${thrPct}%` }}
        />
      )}
    </div>
  );
}
