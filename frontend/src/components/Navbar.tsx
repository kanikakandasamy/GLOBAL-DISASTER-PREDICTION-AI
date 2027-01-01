import { useState } from "react";
import { NavLink } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Globe2,
  Menu,
  Radar,
  ShieldAlert,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { fetchHealth } from "../lib/api";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: Activity },
  { to: "/map", label: "Global Map", icon: Globe2 },
  { to: "/predict", label: "Predictor Lab", icon: SlidersHorizontal },
  { to: "/cyclones", label: "Cyclone Monitor", icon: Radar },
  { to: "/alerts", label: "Alerts & History", icon: AlertTriangle },
  { to: "/models", label: "Models & Data", icon: BarChart3 },
];

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { data: health, isLoading, isError } = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: 30000,
    retry: 1,
  });

  const mlTrained = health?.ml_models_loaded ?? false;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-900 text-slate-100 shadow-sm">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/20 text-sky-400 ring-1 ring-sky-400/30">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">
              GLOBAL DISASTER AI
            </div>
            <div className="text-[11px] text-slate-400">
              Early Warning & Risk Intelligence
            </div>
          </div>
        </div>

        <nav className="hidden items-center gap-1 lg:flex">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  isActive
                    ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/30"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`
              }
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="flex items-center gap-2">
          <div
            title={
              isError
                ? "Backend unreachable"
                : `Database: ${health?.database_backend ?? "unknown"}`
            }
            className={`hidden items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium sm:inline-flex ${
              isError
                ? "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40"
                : isLoading
                ? "bg-slate-700/60 text-slate-300 ring-1 ring-slate-600/40"
                : mlTrained
                ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-400/30"
                : "bg-amber-500/15 text-amber-300 ring-1 ring-amber-400/30"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isError
                  ? "bg-rose-400"
                  : isLoading
                  ? "bg-sky-400 animate-pulse"
                  : mlTrained
                  ? "bg-emerald-400"
                  : "bg-amber-400"
              }`}
            />
            {isError
              ? "API Offline"
              : isLoading
              ? "Checking ML..."
              : mlTrained
              ? "ML Models Ready"
              : "Prototype Fallback"}
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            className="rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
            aria-label="Toggle navigation menu"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <nav className="border-t border-slate-800 bg-slate-900 px-4 py-3 lg:hidden">
          <div className="grid gap-1">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium ${
                    isActive ? "bg-sky-500/20 text-sky-300" : "text-slate-300 hover:bg-slate-800"
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </NavLink>
            ))}
          </div>
        </nav>
      )}
    </header>
  );
}
