import json
import math
from pathlib import Path
from typing import Any

from app.core.config import get_settings

# Curated 35 global monitoring locations selected after Phase 2B coordinate and 16-year GloFAS validation.
# Note: 6 sites flagged geo_holdout=True are strictly excluded from ML training and hyperparameter selection.
DEFAULT_MONITORED_LOCATIONS: list[dict[str, Any]] = [
    {"location_id": "Patna_IN", "name": "Patna", "country": "India", "region": "South Asia", "climate_zone": "Subtropical Monsoon River Basin", "latitude": 25.5941, "longitude": 85.1376, "ghcn_station_id": "IN004102500", "geo_holdout": True},
    {"location_id": "Dhaka_BD", "name": "Dhaka", "country": "Bangladesh", "region": "South Asia", "climate_zone": "Tropical Delta Monsoon", "latitude": 23.8103, "longitude": 90.4125, "ghcn_station_id": "BGM00041923", "geo_holdout": False},
    {"location_id": "Guwahati_IN", "name": "Guwahati", "country": "India", "region": "South Asia", "climate_zone": "Subtropical Brahmaputra Monsoon", "latitude": 26.1445, "longitude": 91.7362, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Kolkata_IN", "name": "Kolkata", "country": "India", "region": "South Asia", "climate_zone": "Tropical Wet-Dry Delta", "latitude": 22.5726, "longitude": 88.3639, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Bangkok_TH", "name": "Bangkok", "country": "Thailand", "region": "Southeast Asia", "climate_zone": "Tropical Savanna Chao Phraya Delta", "latitude": 13.7563, "longitude": 100.5018, "ghcn_station_id": "TH000048455", "geo_holdout": True},
    {"location_id": "Hanoi_VN", "name": "Hanoi", "country": "Vietnam", "region": "Southeast Asia", "climate_zone": "Humid Subtropical Red River Basin", "latitude": 21.0285, "longitude": 105.8542, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Manila_PH", "name": "Manila", "country": "Philippines", "region": "Southeast Asia", "climate_zone": "Tropical Monsoon Typhoon Corridor", "latitude": 14.5995, "longitude": 120.9842, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Jakarta_ID", "name": "Jakarta", "country": "Indonesia", "region": "Southeast Asia", "climate_zone": "Equatorial Tropical Monsoon", "latitude": -6.2088, "longitude": 106.8456, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Tokyo_JP", "name": "Tokyo", "country": "Japan", "region": "East Asia", "climate_zone": "Humid Subtropical Coastal", "latitude": 35.6762, "longitude": 139.6503, "ghcn_station_id": "JA000047662", "geo_holdout": False},
    {"location_id": "Seoul_KR", "name": "Seoul", "country": "South Korea", "region": "East Asia", "climate_zone": "Humid Continental Monsoon", "latitude": 37.5665, "longitude": 126.9780, "ghcn_station_id": "KSM00047108", "geo_holdout": False},
    {"location_id": "Wuhan_CN", "name": "Wuhan", "country": "China", "region": "East Asia", "climate_zone": "Humid Subtropical Yangtze Basin", "latitude": 30.5928, "longitude": 114.3055, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Khartoum_SD", "name": "Khartoum", "country": "Sudan", "region": "Africa", "climate_zone": "Hot Arid Nile Confluence", "latitude": 15.5007, "longitude": 32.5599, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Nairobi_KE", "name": "Nairobi", "country": "Kenya", "region": "Africa", "climate_zone": "Subtropical Highland", "latitude": -1.2921, "longitude": 36.8219, "ghcn_station_id": "KEM00063741", "geo_holdout": False},
    {"location_id": "Bamako_ML", "name": "Bamako", "country": "Mali", "region": "Africa", "climate_zone": "Tropical Savanna Upper Niger", "latitude": 12.6392, "longitude": -8.0029, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Brazzaville_CG", "name": "Brazzaville", "country": "Republic of the Congo", "region": "Africa", "climate_zone": "Tropical Savanna Congo Basin", "latitude": -4.2634, "longitude": 15.2429, "ghcn_station_id": None, "geo_holdout": True},
    {"location_id": "Durban_ZA", "name": "Durban", "country": "South Africa", "region": "Africa", "climate_zone": "Humid Subtropical Coastal", "latitude": -29.8587, "longitude": 31.0218, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Kampala_UG", "name": "Kampala", "country": "Uganda", "region": "Africa", "climate_zone": "Tropical Rainforest Lake Basin", "latitude": 0.3476, "longitude": 32.5825, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "London_UK", "name": "London", "country": "United Kingdom", "region": "Europe", "climate_zone": "Maritime Temperate Basin", "latitude": 51.5074, "longitude": -0.1278, "ghcn_station_id": "UKM00003772", "geo_holdout": True},
    {"location_id": "Paris_FR", "name": "Paris", "country": "France", "region": "Europe", "climate_zone": "Oceanic Temperate Seine Basin", "latitude": 48.8566, "longitude": 2.3522, "ghcn_station_id": "FRM00007156", "geo_holdout": False},
    {"location_id": "Frankfurt_DE", "name": "Frankfurt", "country": "Germany", "region": "Europe", "climate_zone": "Temperate Rhine-Main Basin", "latitude": 50.1109, "longitude": 8.6821, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Seville_ES", "name": "Seville", "country": "Spain", "region": "Europe", "climate_zone": "Mediterranean Hot-Summer Heat Zone", "latitude": 37.3891, "longitude": -5.9845, "ghcn_station_id": "SPE00120512", "geo_holdout": False},
    {"location_id": "Rome_IT", "name": "Rome", "country": "Italy", "region": "Europe", "climate_zone": "Mediterranean Tiber Basin", "latitude": 41.9028, "longitude": 12.4964, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Budapest_HU", "name": "Budapest", "country": "Hungary", "region": "Europe", "climate_zone": "Humid Continental Danube Basin", "latitude": 47.4979, "longitude": 19.0402, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "NewYork_US", "name": "New York", "country": "USA", "region": "North America", "climate_zone": "Humid Subtropical / Temperate Coastal", "latitude": 40.7812, "longitude": -73.9665, "ghcn_station_id": "USW00094728", "geo_holdout": True},
    {"location_id": "Phoenix_US", "name": "Phoenix", "country": "USA", "region": "North America", "climate_zone": "Hot Arid Desert", "latitude": 33.4484, "longitude": -112.0740, "ghcn_station_id": "USW00023183", "geo_holdout": False},
    {"location_id": "Houston_US", "name": "Houston", "country": "USA", "region": "North America", "climate_zone": "Humid Subtropical Gulf Flood Zone", "latitude": 29.7604, "longitude": -95.3698, "ghcn_station_id": "USW00012918", "geo_holdout": False},
    {"location_id": "StLouis_US", "name": "St. Louis", "country": "USA", "region": "North America", "climate_zone": "Humid Continental Mississippi Basin", "latitude": 38.6270, "longitude": -90.1994, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Montreal_CA", "name": "Montreal", "country": "Canada", "region": "North America", "climate_zone": "Humid Continental St. Lawrence", "latitude": 45.5017, "longitude": -73.5673, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "MexicoCity_MX", "name": "Mexico City", "country": "Mexico", "region": "North America", "climate_zone": "Subtropical Highland Basin", "latitude": 19.4326, "longitude": -99.1332, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Manaus_BR", "name": "Manaus", "country": "Brazil", "region": "South America", "climate_zone": "Equatorial Amazon Basin", "latitude": -3.1190, "longitude": -60.0217, "ghcn_station_id": "BRM00082331", "geo_holdout": True},
    {"location_id": "SaoPaulo_BR", "name": "Sao Paulo", "country": "Brazil", "region": "South America", "climate_zone": "Humid Subtropical Highland", "latitude": -23.5505, "longitude": -46.6333, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Rosario_AR", "name": "Rosario", "country": "Argentina", "region": "South America", "climate_zone": "Humid Subtropical Parana Basin", "latitude": -32.9442, "longitude": -60.6505, "ghcn_station_id": "ARM00087480", "geo_holdout": False},
    {"location_id": "Bogota_CO", "name": "Bogota", "country": "Colombia", "region": "South America", "climate_zone": "Tropical Highland", "latitude": 4.7110, "longitude": -74.0721, "ghcn_station_id": None, "geo_holdout": False},
    {"location_id": "Brisbane_AU", "name": "Brisbane", "country": "Australia", "region": "Oceania", "climate_zone": "Humid Subtropical River Basin", "latitude": -27.4705, "longitude": 153.0260, "ghcn_station_id": "ASN00040913", "geo_holdout": False},
    {"location_id": "Melbourne_AU", "name": "Melbourne", "country": "Australia", "region": "Oceania", "climate_zone": "Temperate Oceanic Yarra Basin", "latitude": -37.8136, "longitude": 144.9631, "ghcn_station_id": None, "geo_holdout": False},
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_curated_locations(artifacts_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load curated monitored locations from exported ML artifact JSON or built-in defaults."""
    base_dir = artifacts_dir or get_settings().ml_artifacts_path
    catalog_file = base_dir / "locations_catalog.json"
    if catalog_file.exists():
        data = json.loads(catalog_file.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    return [dict(item) for item in DEFAULT_MONITORED_LOCATIONS]
