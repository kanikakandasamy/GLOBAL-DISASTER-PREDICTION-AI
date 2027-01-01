import { Clock, Database, Info } from "lucide-react";
import type { DataSourceProvenance } from "../types/api";

export function ProvenanceBanner({
  sources,
  disclosures,
  mode,
}: {
  sources: DataSourceProvenance[];
  disclosures: string[];
  mode?: "live_assessment" | "scenario_simulation";
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/90 p-4 text-xs text-slate-600">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/80 pb-2.5">
        <div className="flex items-center gap-2 font-semibold text-slate-800">
          <Database className="h-4 w-4 text-sky-600" />
          <span>Data Provenance & Scientific Disclosures</span>
        </div>
        {mode && (
          <span
            className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
              mode === "scenario_simulation"
                ? "bg-purple-100 text-purple-800"
                : "bg-sky-100 text-sky-800"
            }`}
          >
            {mode === "scenario_simulation" ? "Scenario Simulation Input" : "Live Open-Meteo & GloFAS"}
          </span>
        )}
      </div>

      {sources.length > 0 && (
        <div className="mt-3 grid gap-2.5 md:grid-cols-2">
          {sources.map((src, idx) => (
            <div key={idx} className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="flex items-center justify-between gap-2 font-medium text-slate-800">
                <span>{src.source_name}</span>
                <span className="inline-flex items-center gap-1 font-mono-num text-[11px] text-slate-500">
                  <Clock className="h-3 w-3" />
                  {src.retrieved_at_utc.slice(0, 19).replace("T", " ")} UTC
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-500">{src.freshness_note}</p>
              <p className="mt-1 text-[11px] text-slate-400">{src.attribution}</p>
            </div>
          ))}
        </div>
      )}

      {disclosures.length > 0 && (
        <ul className="mt-3 space-y-1">
          {disclosures.map((d, i) => (
            <li key={i} className="flex items-start gap-2 text-[11px] leading-relaxed text-slate-600">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span>{d}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
