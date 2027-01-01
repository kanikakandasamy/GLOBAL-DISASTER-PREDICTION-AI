# Global Disaster Prediction & Early Warning System
### Mini-Project Presentation Deck Outline & Live Demo Script

---

## Slide 1 — Title & Scope
- **Title:** Global Disaster Prediction and Early Warning System
- **Author:** Kanika Kandasamy
- **Domain:** AI & Data Science Full-Stack Decision Support Platform
- **Hazard Scope (4 Pillars):**
  1. Flood Risk Assessment (Next 72h GloFAS Hydrological Proxy)
  2. Heavy Rainfall Risk Assessment (Next 24h Strictly Lagged Meteorology)
  3. Heatwave Risk Assessment (Next 24h Multi-Day Thermal Persistence)
  4. Cyclone Monitoring (Live GDACS Advisories & NASA EONET Storm Tracks)

---

## Slide 2 — Problem Statement & Motivation
- Climate extremes (riverine floods, cloudbursts, multi-day urban heatwaves, tropical cyclones) cause severe loss of life and infrastructure damage worldwide.
- Challenges for educational/open decision-support systems:
  - Meteorological extremes are rare (`~1.5%–11%` positive rates), creating class imbalance.
  - Global models often memorize station coordinates or leak future weather values unless strict temporal and spatial isolation is enforced.
  - Users need transparent risk probabilities paired with real-time observation timestamps and clear scientific limitations—not black-box scores.

---

## Slide 3 — Objectives
1. Curate a verified 16-year (`2010–2025`) global multi-source dataset across diverse climate zones using Open-Meteo ERA5, CEMS GloFAS river discharge, and NOAA GHCN-Daily station gauges.
2. Prevent future and spatial data leakage using chronological splits (`2010–2021` train / `2022–2023` validation / `2024–2025` holdout test) plus 6 unseen geographic holdout cities.
3. Train, compare, calibrate, and evaluate Scikit-learn risk models with transparent PR-AUC, ROC-AUC, Brier Score, and permutation feature importances.
4. Build a full-stack FastAPI + PostgreSQL/SQLite + React/Leaflet/Recharts web platform with live telemetry, scenario stress-testing, cyclone tracking, and alert lifecycle management.

---

## Slide 4 — System Architecture
```text
[React + TypeScript + Tailwind UI]
   ├── Overview & Quick Assessment
   ├── Interactive Leaflet World Map
   ├── Predictor Lab (Live Telemetry + Scenario Simulator)
   ├── Cyclone Monitor (GDACS RSS + NASA EONET Tracks)
   ├── Alerts Queue & Prediction History
   └── ML Governance & Model Metrics
            │  HTTP JSON (/api/v1)
            ▼
[FastAPI REST Backend]
   ├── ML Inference Service (Calibrated Scikit-learn .joblib)
   ├── Live Weather & GloFAS Service (Open-Meteo + TTLCache)
   ├── Cyclone Feed Service (GDACS XML + NASA EONET v3)
   ├── Alert & Assessment Engine (SQLAlchemy 2.0 + Alembic)
            │
            ▼
[PostgreSQL (Supabase) / SQLite Local Dev DB]
```

---

## Slide 5 — Multi-Source Dataset Engineering & Validation
- **Open-Meteo Archive (ERA5 Reanalysis):** Daily temperatures, apparent heat index, precipitation, wind gusts, and hourly humidity, pressure, and soil moisture (`0–7 cm`).
- **Open-Meteo Flood (CEMS GloFAS):** Daily modeled river discharge (`m³/s`) across curated global river basins; low-variability/ephemeral stations excluded via objective 16-year flow checks.
- **NOAA GHCN-Daily (`by_station` CSVs):** Physical weather gauges across 15 reference stations used to cross-validate ERA5 temperature/rainfall agreement (MAE diagnostics).
- **Quality Policy:** Zero synthetic observations fabricated; zero silent missing-value zero imputation.

---

## Slide 6 — Strict Anti-Leakage ML Design
- **Train Baseline (`2010–2021` Geo-Train):** Used exclusively for percentile thresholds (Flood Q95, Heavy Rain Wet P95, Heatwave DOY P90/P50), model fitting, and 3-fold sigmoid calibration.
- **Validation (`2022–2023` Geo-Train):** Used exclusively to select between `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` via PR-AUC and tune F1 thresholds.
- **Temporal & Geographic Holdouts (`2024–2025` + 6 Unseen Cities):** `Patna_IN`, `Bangkok_TH`, `Brazzaville_CG`, `London_UK`, `NewYork_US`, `Manaus_BR` are never seen during training or tuning; boundary-crossing target windows are masked out.

---

## Slide 7 — Cyclone Monitoring Strategy
- **Why No ML Cyclone-Formation Model?** Tropical cyclogenesis depends on synoptic oceanic heat content, wind shear, and vortex dynamics not suited to single-point weather classification.
- **Implemented Approach:** Direct live aggregation of official **GDACS 7-day Tropical Cyclone RSS** alerts and **NASA EONET v3 Severe Storms** satellite coordinates/tracks, preserving UTC timestamps and explicitly separating observations from bulletins.

---

## Slide 8 — Live Institution Demo Walkthrough (3-Minute Script)
1. **Home Overview (`/`):** Point out System Status pill (`ML Models Ready`), KPI cards, and run a 1-click live assessment on `Patna, India` or `Dhaka, Bangladesh`.
2. **Global World Map (`/map`):** Filter regions, inspect station markers & geographic holdout rings, click any coordinate on the map to fetch live Open-Meteo + GloFAS telemetry and watch Recharts 21-day curves render live.
3. **Predictor Lab (`/predict`):** Toggle to **Scenario Simulator**, apply the **Monsoon Flood Preset** or **Urban Heat Dome Preset**, explain why it is transparently labeled `Scenario Simulation` (not live observations), and inspect top driving features.
4. **Cyclone Monitor (`/cyclones`):** Show live feed status timestamps and recent storm tracks on Leaflet.
5. **Alerts & History (`/alerts`):** Demonstrate acknowledging/resolving a generated advisory alert stored in the database.
6. **Models & Data (`/models`):** Present real validation/test metrics, confusion matrices, permutation feature importances, GHCN cross-validation MAE, and ethical limitations.

---

## Slide 9 — Testing, Limitations & Future Scope
- **Testing:** Automated `pytest` coverage for ML leakage guards, training/serialization smoke tests, FastAPI routes, DB persistence, plus TypeScript compilation (`tsc -b && vite build`) and CI via GitHub Actions.
- **Honest Limitations:** Proxy flood/heatwave labels vs insurance loss claims; ERA5/GloFAS coarse grid smoothing localized flash floods; seasonal baseline station assumptions for unmonitored custom coordinates.
- **Future Work:** Verified historical disaster impact catalogs (EM-DAT / FloodList), probabilistic ensemble calibration per Köppen climate zone, and regional radar nowcasting ingestion.
