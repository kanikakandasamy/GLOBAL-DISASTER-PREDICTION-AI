import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from threading import Lock
from typing import Any

import httpx
from cachetools import TTLCache

from app.core.config import Settings, get_settings
from app.schemas.common import DataSourceProvenance
from app.schemas.cyclones import CycloneEventRead, CyclonesLiveResponse, CycloneTrackPoint

GDACS_NS = {
    "gdacs": "http://www.gdacs.org",
    "georss": "http://www.georss.org/georss",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def _parse_georss_point(point_text: str | None) -> tuple[float | None, float | None]:
    """Parse 'lat lon' string from GeoRSS point tags."""
    if not point_text:
        return None, None
    parts = point_text.strip().split()
    if len(parts) != 2:
        return None, None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None, None


class LiveCycloneService:
    """Fetches and normalizes live tropical cyclone data from GDACS RSS and NASA EONET v3."""

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._cache: TTLCache[str, CyclonesLiveResponse] = TTLCache(
            maxsize=8, ttl=max(120, self.settings.CACHE_TTL_SECONDS)
        )
        self._lock = Lock()

    def _fetch_gdacs_cyclones(self, client: httpx.Client) -> tuple[list[CycloneEventRead], str | None]:
        """Retrieve active 7-day tropical cyclone (TC) bulletins from GDACS RSS."""
        events: list[CycloneEventRead] = []
        try:
            resp = client.get(self.settings.GDACS_FEED_URL)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            all_items = root.findall(".//item")
            for item in all_items:
                ev_type = (item.findtext("gdacs:eventtype", "", GDACS_NS) or "").upper()
                if ev_type != "TC":
                    continue
                lat, lon = _parse_georss_point(item.findtext("georss:point", "", GDACS_NS))
                alert_level = (item.findtext("gdacs:alertlevel", "Advisory", GDACS_NS) or "Advisory").title()
                title = (item.findtext("title", "") or "GDACS Tropical Cyclone").strip()
                link = (item.findtext("link", "") or "").strip() or None
                guid = (item.findtext("guid", "") or title).strip()
                pub_date = (item.findtext("pubDate", "") or "").strip() or None
                from_date = (item.findtext("gdacs:fromdate", "", GDACS_NS) or "").strip() or None
                to_date = (item.findtext("gdacs:todate", "", GDACS_NS) or "").strip() or None
                severity_el = item.find("gdacs:severity", GDACS_NS)
                severity_text = severity_el.text.strip() if (severity_el is not None and severity_el.text) else None
                desc = (item.findtext("description", "") or "").strip() or None
                is_current = (item.findtext("gdacs:iscurrent", "true", GDACS_NS) or "").lower() == "true"

                track = []
                if lat is not None and lon is not None:
                    track.append(CycloneTrackPoint(date=pub_date or from_date, latitude=lat, longitude=lon))

                events.append(
                    CycloneEventRead(
                        event_id=f"gdacs:{guid}",
                        source="GDACS",
                        title=title,
                        category="Tropical Cyclone (Active Bulletin)" if is_current else "Tropical Cyclone (Recent Bulletin)",
                        alert_level=alert_level,
                        latitude=lat,
                        longitude=lon,
                        published_at=from_date or pub_date,
                        updated_at=to_date or pub_date,
                        data_kind="advisory_bulletin",
                        is_observation_vs_forecast="Official multi-agency hazard bulletin & advisory summary",
                        source_url=link,
                        description=desc,
                        severity_summary=severity_text,
                        track_points=track,
                        metadata={"event_type": ev_type, "is_current": is_current},
                    )
                )
            return events, None
        except Exception as exc:
            return [], f"GDACS feed temporarily unavailable ({type(exc).__name__}: {exc})"

    def _fetch_eonet_cyclones(self, client: httpx.Client) -> tuple[list[CycloneEventRead], str | None]:
        """Retrieve open and recent (45-day) severe storm tracks from NASA EONET v3."""
        events: list[CycloneEventRead] = []
        base = self.settings.NASA_EONET_BASE_URL.rstrip("/")
        try:
            resp = client.get(
                f"{base}/events",
                params={"category": "severeStorms", "status": "all", "days": 45, "limit": 20},
            )
            resp.raise_for_status()
            payload = resp.json()
            for ev in payload.get("events", []):
                ev_id = str(ev.get("id", "unknown"))
                title = str(ev.get("title", "Severe Storm Event"))
                closed_at = ev.get("closed")
                is_open = closed_at is None
                geoms = ev.get("geometry", []) or []

                track: list[CycloneTrackPoint] = []
                for g in geoms:
                    coords = g.get("coordinates")
                    if isinstance(coords, list) and len(coords) >= 2 and isinstance(coords[0], (int, float)):
                        lon_val, lat_val = float(coords[0]), float(coords[1])
                        mag = g.get("magnitudeValue")
                        track.append(
                            CycloneTrackPoint(
                                date=g.get("date"),
                                latitude=lat_val,
                                longitude=lon_val,
                                magnitude_value=float(mag) if isinstance(mag, (int, float)) else None,
                                magnitude_unit=g.get("magnitudeUnit"),
                            )
                        )

                latest_pt = track[-1] if track else None
                max_wind = max((pt.magnitude_value for pt in track if pt.magnitude_value is not None), default=None)
                if not is_open:
                    alert_lvl = "Closed (Recent 45d)"
                elif max_wind is not None and max_wind >= 64:
                    alert_lvl = "Red"
                elif max_wind is not None and max_wind >= 45:
                    alert_lvl = "Orange"
                else:
                    alert_lvl = "Advisory"

                events.append(
                    CycloneEventRead(
                        event_id=ev_id,
                        source="NASA EONET",
                        title=title,
                        category="Active Severe Storm" if is_open else "Recent Storm Track (Closed)",
                        alert_level=alert_lvl,
                        latitude=latest_pt.latitude if latest_pt else None,
                        longitude=latest_pt.longitude if latest_pt else None,
                        published_at=track[0].date if track else None,
                        updated_at=closed_at or (latest_pt.date if latest_pt else None),
                        data_kind="satellite_event_track",
                        is_observation_vs_forecast=(
                            "Observed satellite/best-track storm positions (not an NWP cyclone formation forecast)"
                        ),
                        source_url=ev.get("link") or (ev.get("sources", [{}])[0].get("url") if ev.get("sources") else None),
                        description=f"{len(track)} observed track fixes recorded via NASA EONET.",
                        severity_summary=f"Peak reported wind: {max_wind:.0f} kts" if max_wind is not None else None,
                        track_points=track,
                        metadata={"is_open": is_open, "closed_at": closed_at, "track_fix_count": len(track)},
                    )
                )
            return events, None
        except Exception as exc:
            return [], f"NASA EONET v3 feed temporarily unavailable ({type(exc).__name__}: {exc})"

    def get_live_cyclones(self, bypass_cache: bool = False) -> CyclonesLiveResponse:
        """Return merged live GDACS + NASA EONET cyclone feed state."""
        if not bypass_cache:
            with self._lock:
                cached = self._cache.get("live")
                if cached is not None:
                    return cached

        retrieved_at = datetime.now(timezone.utc).isoformat()
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.settings.EXTERNAL_API_TIMEOUT_SECONDS, follow_redirects=True)
        try:
            gdacs_events, gdacs_err = self._fetch_gdacs_cyclones(client)
            eonet_events, eonet_err = self._fetch_eonet_cyclones(client)
        finally:
            if owns_client:
                client.close()

        notes: list[str] = []
        if gdacs_err:
            notes.append(gdacs_err)
        elif len(gdacs_events) == 0:
            notes.append("GDACS 7-day RSS checked live: 0 active tropical cyclone (TC) bulletins currently issued.")

        if eonet_err:
            notes.append(eonet_err)
        else:
            open_eonet = sum(1 for e in eonet_events if e.metadata.get("is_open"))
            notes.append(
                f"NASA EONET v3 checked live: {open_eonet} open severe storm(s) and "
                f"{len(eonet_events) - open_eonet} recent closed track(s) in the last 45 days."
            )

        if gdacs_err and eonet_err:
            feed_status = "unavailable"
        elif gdacs_err or eonet_err:
            feed_status = "degraded"
        else:
            feed_status = "live"

        merged_events = gdacs_events + eonet_events
        active_only_count = len(gdacs_events) + sum(1 for e in eonet_events if e.metadata.get("is_open"))

        result = CyclonesLiveResponse(
            retrieved_at_utc=retrieved_at,
            feed_status=feed_status,
            active_count=active_only_count,
            gdacs_count=len(gdacs_events),
            nasa_eonet_count=len(eonet_events),
            feed_notes=notes,
            events=merged_events,
            sources=[
                DataSourceProvenance(
                    source_name="GDACS Tropical Cyclone 7-Day RSS",
                    endpoint=self.settings.GDACS_FEED_URL,
                    retrieved_at_utc=retrieved_at,
                    data_kind="live_advisory_feed",
                    freshness_note="Live XML feed checked directly from GDACS (TC bulletins only).",
                    attribution="Global Disaster Alert and Coordination System (GDACS).",
                ),
                DataSourceProvenance(
                    source_name="NASA EONET v3 Severe Storms API",
                    endpoint=f"{self.settings.NASA_EONET_BASE_URL.rstrip('/')}/events?category=severeStorms",
                    retrieved_at_utc=retrieved_at,
                    data_kind="live_advisory_feed",
                    freshness_note="Observed storm coordinates and historical 45-day tracks; no cyclone-formation ML claims.",
                    attribution="NASA Earth Observatory Natural Event Tracker (EONET v3).",
                ),
            ],
        )

        with self._lock:
            self._cache["live"] = result
        return result
