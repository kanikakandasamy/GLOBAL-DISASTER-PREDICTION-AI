# Global Disaster Prediction and Early Warning System

An AI & Data Science full-stack web application for **global multi-hazard risk assessment, hydrological anomaly detection, and live tropical cyclone monitoring**, built with React, TypeScript, Tailwind CSS, Leaflet, Recharts, FastAPI, Scikit-learn, and PostgreSQL (Supabase).

> **Live Demo:** *Deployment link will be published here after Milestone 4 cloud deployment verification.*  
> **Repository:** [`kanikakandasamy/GLOBAL-DISASTER-PREDICTION-AI`](https://github.com/kanikakandasamy/GLOBAL-DISASTER-PREDICTION-AI)

---

## Core Modules

1. **Flood Risk Assessment (`Next 72h`):** Calibrated Scikit-learn model combining multi-day rainfall accumulation (`1d/3d/7d/14d`), soil moisture (`0–7 cm`), humidity, sea-level pressure, elevation, and Copernicus CEMS GloFAS river discharge anomalies against 2010–2021 station baselines (*explicitly disclosed as hydrological proxy labels*).
2. **Heavy Rainfall Risk Assessment (`Next 24h`):** Strictly lagged day-`t` meteorological predictors (temperature, relative humidity, 24h barometric pressure drop, wind gusts, soil moisture, prior rainfall) predicting exceedance of location-specific extreme wet-day thresholds.
3. **Heatwave Risk Assessment (`Next 24h`):** Multi-day persistence model tracking seasonal day-of-year `p90` daytime (`Tmax`) and `p50` nighttime (`Tmin`) anomalies plus consecutive hot-day streaks.
4. **Live Cyclone Monitoring:** Direct aggregation of official **GDACS 7-day Tropical Cyclone RSS** bulletins and **NASA EONET v3 Severe Storms** satellite tracks with timestamps, wind speeds (`kts`), and observation-vs-bulletin distinctions.

---

## Technology Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Leaflet (`react-leaflet`), Recharts, TanStack Query, Axios
- **Backend:** Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, `httpx`, `cachetools`
- **Machine Learning:** Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `CalibratedClassifierCV`), Pandas, NumPy, `joblib`
- **Database:** PostgreSQL (Supabase in production via `DATABASE_URL`; local SQLite fallback when unset)
- **CI & Verification:** `pytest`, TypeScript (`tsc -b`), GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))

---

## Repository Structure

```text
GLOBAL_DISASTER_PREDICTION_AI/
├── .github/workflows/ci.yml       # Automated ML, Backend & Frontend CI
├── backend/
│   ├── alembic/                   # Database migrations
│   ├── app/
│   │   ├── api/v1/                # Locations, Weather, Predictions, Cyclones, Alerts, Models
│   │   ├── core/config.py         # Pydantic Settings (Supabase PG / SQLite fallback)
│   │   ├── db/                    # SQLAlchemy 2.0 session & schema init
│   │   ├── ml_artifacts/          # Trained .joblib models, registry & evaluation reports
│   │   ├── models/                # ORM models
│   │   ├── schemas/               # Pydantic v2 contracts
│   │   ├── services/              # Open-Meteo, GDACS/EONET, ML inference & Alert engine
│   │   └── main.py                # FastAPI entrypoint
│   ├── tests/                     # Backend unit & API tests
│   ├── alembic.ini
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/            # Navbar, HazardGaugeCard, Charts, ProvenanceBanner
│   │   ├── pages/                 # Overview, GlobalMap, PredictorLab, Cyclones, Alerts, Models
│   │   ├── lib/api.ts             # Typed Axios client
│   │   └── types/api.ts           # TypeScript API models
│   ├── vercel.json
│   └── package.json
├── ml/
│   ├── src/
│   │   ├── validate_coordinates.py
│   │   ├── dataset_prep.py        # Resumable collector, QC & anti-leakage builder
│   │   ├── features.py            # Feature & target schema definitions
│   │   ├── train.py               # Model training, calibration & artifact export
│   │   └── evaluate.py            # Temporal & geographic holdout metrics
│   ├── tests/
│   └── requirements-ml.txt
├── docs/
│   ├── PROJECT_REPORT.md          # Complete academic project documentation
│   ├── MINI_PROJECT_PRESENTATION.md
│   └── DEPLOYMENT_GUIDE.md
├── .env.example
├── render.yaml
└── README.md
```

---

## Local Setup & Running Instructions

### 1. Environment Configuration
```powershell
Copy-Item .env.example .env
# Optional: set DATABASE_URL to your Supabase PostgreSQL URL; leave blank for local SQLite dev DB.
```

### 2. Backend & ML Environment (Python 3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn --app-dir backend app.main:app --reload --port 8000
```
API docs will be available at `http://localhost:8000/docs` and health status at `http://localhost:8000/health`.

### 3. Frontend Dashboard (Node.js)
```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```
Open `http://localhost:5173`.

### 4. Re-running Offline ML Pipeline (Optional)
```powershell
.\.venv\Scripts\python.exe ml\src\dataset_prep.py --mode pilot
.\.venv\Scripts\python.exe ml\src\dataset_prep.py --mode full --stage collect --batch-size 10 --batch-index 0
.\.venv\Scripts\python.exe ml\src\dataset_prep.py --mode full --stage process
.\.venv\Scripts\python.exe ml\src\train.py --mode full
```

---

## Automated Tests

```powershell
# ML pipeline & anti-leakage tests
.\.venv\Scripts\python.exe -m pytest ml\tests -v

# Backend FastAPI, database, ML inference & error handling tests
.\.venv\Scripts\python.exe -m pytest --rootdir=backend -o pythonpath=backend backend\tests -v

# Frontend TypeScript check & Vite bundle
npm --prefix frontend run build
```

---

## Data Sources & Attribution

- **Weather & River Discharge:** [Open-Meteo.com](https://open-meteo.com/) (Copernicus C3S ERA5 Reanalysis, Forecast API, and CEMS GloFAS Flood API), licensed under **CC BY 4.0**.
- **Gauge Cross-Validation:** NOAA Global Historical Climatology Network Daily (`noaa-ghcn-pds`), **CC0-1.0**.
- **Cyclone Monitoring:** Global Disaster Alert and Coordination System (**GDACS**) & NASA Earth Observatory Natural Event Tracker (**EONET v3**).

See [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) and [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md) for methodological details and deployment steps.
