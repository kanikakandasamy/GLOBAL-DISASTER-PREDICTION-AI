import { CircleMarker, MapContainer, Polyline, Popup, TileLayer } from "react-leaflet";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Clock, ExternalLink, Info, Radar, RefreshCw } from "lucide-react";
import { fetchLiveCyclones } from "../lib/api";
import { ProvenanceBanner } from "../components/ProvenanceBanner";

export function CyclonesPage() {
  const queryClient = useQueryClient();
  const { data, isLoading, isFetching } = useQuery({
    queryKey: ["cyclones"],
    queryFn: () => fetchLiveCyclones(false),
  });

  const refreshMutation = useMutation({
    mutationFn: () => fetchLiveCyclones(true),
    onSuccess: (fresh) => {
      queryClient.setQueryData(["cyclones"], fresh);
      queryClient.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const busy = isFetching || refreshMutation.isPending;
  const events = data?.events ?? [];

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-5 shadow-sm sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <Radar className="h-5 w-5 text-teal-600" />
            <span>Global Tropical Cyclone Monitoring</span>
          </h1>
          <p className="text-xs text-slate-500">
            External meteorological & disaster monitoring feed from GDACS 7-day RSS and NASA EONET v3 Severe Storms (tracks only; no ML cyclone-formation claims).
          </p>
        </div>

        <button
          type="button"
          onClick={() => refreshMutation.mutate()}
          disabled={busy}
          className="inline-flex items-center gap-1.5 self-start rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
          <span>{refreshMutation.isPending ? "Refreshing..." : "Refresh Live Feeds"}</span>
        </button>
      </div>

      {/* Feed Freshness & Summary KPIs */}
      <div className="grid gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">Feed Status</div>
          <div className="mt-1 text-lg font-bold capitalize text-slate-900">
            {isLoading ? "Checking..." : data?.feed_status ?? "Unknown"}
          </div>
          <div className="font-mono-num mt-1 flex items-center gap-1 text-[11px] text-slate-400">
            <Clock className="h-3 w-3" />
            {data?.retrieved_at_utc ? `${data.retrieved_at_utc.slice(0, 19).replace("T", " ")} UTC` : "—"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">Currently Active Storms</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-slate-900">
            {data?.active_count ?? 0}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Open GDACS TC + EONET alerts</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">GDACS 7-Day TC Bulletins</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-slate-900">
            {data?.gdacs_count ?? 0}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Official agency alert RSS</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs text-slate-500">NASA EONET Tracks (45d)</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-slate-900">
            {data?.nasa_eonet_count ?? 0}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Open + recent closed trajectories</div>
        </div>
      </div>

      {/* Feed Status Notes */}
      {data?.feed_notes && data.feed_notes.length > 0 && (
        <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-4 text-xs text-teal-900">
          <div className="flex items-center gap-2 font-semibold">
            <Info className="h-4 w-4 text-teal-700" />
            <span>Live Telemetry Check Summary</span>
          </div>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            {data.feed_notes.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Cyclone Track Map */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5 text-xs text-slate-600">
          <span className="font-semibold text-slate-800">Observed Storm Tracks & Positions</span>
          <div className="flex items-center gap-4 text-[11px]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-600" /> Active / Open Storm
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-teal-600" /> Recent Track (Last 45d)
            </span>
          </div>
        </div>
        <div className="h-[400px] w-full">
          <MapContainer center={[10, 80]} zoom={2} minZoom={2} worldCopyJump={true} className="h-full w-full">
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            />
            {events.map((ev) => {
              const isOpen = Boolean(ev.metadata?.is_open ?? ev.source === "GDACS");
              const coords = ev.track_points.map((pt) => [pt.latitude, pt.longitude] as [number, number]);
              return (
                <div key={ev.event_id}>
                  {coords.length > 1 && (
                    <Polyline
                      positions={coords}
                      pathOptions={{
                        color: isOpen ? "#e11d48" : "#0d9488",
                        weight: 2.5,
                        dashArray: isOpen ? undefined : "5 4",
                      }}
                    />
                  )}
                  {ev.track_points.map((pt, idx) => (
                    <CircleMarker
                      key={`${ev.event_id}-${idx}`}
                      center={[pt.latitude, pt.longitude]}
                      radius={idx === ev.track_points.length - 1 ? 7 : 3.5}
                      pathOptions={{
                        color: "#ffffff",
                        weight: 1.5,
                        fillColor: isOpen ? "#e11d48" : "#0d9488",
                        fillOpacity: 0.9,
                      }}
                    >
                      <Popup>
                        <div className="space-y-1 text-xs">
                          <div className="font-bold text-slate-900">{ev.title}</div>
                          <div className="text-slate-500">
                            {ev.source} • {ev.category}
                          </div>
                          {pt.date && (
                            <div className="font-mono-num text-[11px]">
                              Fix: {pt.date.slice(0, 19).replace("T", " ")} UTC
                            </div>
                          )}
                          {pt.magnitude_value !== null && (
                            <div className="font-mono-num font-semibold text-teal-700">
                              Wind: {pt.magnitude_value} {pt.magnitude_unit ?? "kts"}
                            </div>
                          )}
                        </div>
                      </Popup>
                    </CircleMarker>
                  ))}
                </div>
              );
            })}
          </MapContainer>
        </div>
      </div>

      {/* Storm Event Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Cyclone Advisories & Observed Satellite Tracks
        </h2>
        {events.length > 0 ? (
          <div className="grid gap-3 md:grid-cols-2">
            {events.map((ev) => (
              <div key={ev.event_id} className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-bold text-slate-900">{ev.title}</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {ev.source} • {ev.category}
                    </div>
                  </div>
                  <span
                    className={`shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                      ev.alert_level.includes("Red")
                        ? "bg-rose-100 text-rose-800"
                        : ev.alert_level.includes("Orange")
                        ? "bg-orange-100 text-orange-800"
                        : "bg-slate-200 text-slate-700"
                    }`}
                  >
                    {ev.alert_level}
                  </span>
                </div>

                <div className="mt-2.5 space-y-1 text-[11px] text-slate-600">
                  {ev.latitude !== null && ev.longitude !== null && (
                    <div className="font-mono-num">
                      Latest Fix: {ev.latitude.toFixed(2)}°, {ev.longitude.toFixed(2)}°
                    </div>
                  )}
                  {ev.severity_summary && <div className="font-medium text-slate-800">{ev.severity_summary}</div>}
                  <div>
                    <strong>Classification:</strong> {ev.is_observation_vs_forecast}
                  </div>
                  <div className="font-mono-num text-slate-500">
                    Updated: {ev.updated_at ?? ev.published_at ?? "—"}
                  </div>
                </div>

                {ev.source_url && (
                  <a
                    href={ev.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-2.5 inline-flex items-center gap-1 font-medium text-sky-600 hover:text-sky-700"
                  >
                    <span>Official Source Record</span>
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="py-6 text-center text-xs text-slate-500">
            No GDACS TC alerts or EONET severe storm events returned in the checked window.
          </p>
        )}
      </div>

      {data && (
        <ProvenanceBanner
          sources={data.sources}
          disclosures={[
            "Cyclone monitoring relies strictly on official GDACS 7-day tropical cyclone advisories and NASA EONET v3 satellite storm coordinates rather than unverified cyclone-formation ML predictions.",
          ]}
        />
      )}
    </div>
  );
}
