"""Standalone helper script to initialize DB schema and idempotently seed curated stations."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.session import SessionLocal, init_db
from app.services.alert_service import seed_monitored_locations
from app.services.catalog import load_curated_locations


def main() -> None:
    """Create tables if missing and seed all curated monitoring locations."""
    init_db()
    locations = load_curated_locations()
    with SessionLocal() as db:
        added = seed_monitored_locations(db, locations)
    print(f"Database initialized. Curated stations total={len(locations)}, newly_seeded={added}")


if __name__ == "__main__":
    main()
