# Global Disaster Prediction and Early Warning System
### Technical Project Report

---

## 1. Abstract
Extreme hydrometeorological and thermal events—riverine flooding, intense cloudburst rainfall, persistent multi-day heatwaves, and tropical cyclones—pose growing risks to human life, infrastructure, and agriculture. This project presents the **Global Disaster Prediction and Early Warning System**, an AI & Data Science full-stack web platform combining curated multi-source historical Earth-observation data (`2010–2025`), calibrated Scikit-learn risk models, live meteorological/hydrological APIs, and persistent early warning alert management. Designed with strict anti-leakage safeguards, the system trains probabilistic classifiers for **Flood Risk** (72-hour GloFAS hydrological proxy), **Heavy Rainfall Risk** (next-24-hour extreme precipitation exceedance), and **Heatwave Risk** (next-24-hour multi-day thermal persistence), alongside live **Tropical Cyclone Monitoring** backed by GDACS and NASA EONET feeds.

---

## 2. Problem Statement
Public weather portals frequently provide raw forecasts without unified multi-hazard risk scoring, model explainability, or historical anomaly context. Conversely, many student ML weather demos suffer from target leakage, random k-fold mixing across sequential days, spatial coordinate overfitting, silent zero imputation of missing gauge readings, or fabricated metrics. There is a clear need for an interpretable, scientifically honest, modular full-stack platform that separates live observations from NWP forecasts and stress-test simulations while demonstrating reproducible ML engineering.

---

## 3. Objectives
1. **Verified Global Dataset Pipeline:** Collect and audit `2010–2025` daily weather, hourly soil moisture/humidity/pressure, GloFAS river discharge, and NOAA GHCN-Daily reference gauge records across geographically diverse basins.
2. **Leakage-Free Model Development:** Enforce chronological partitioning (`2010–2021` train & climatology baseline, `2022–2023` validation selection, `2024–2025` holdout test) and exclude 6 geographic holdout cities (`Patna_IN`, `Bangkok_TH`, `Brazzaville_CG`, `London_UK`, `NewYork_US`, `Manaus_BR`) completely from model fitting and tuning.
3. **Interpretable Calibrated Inference:** Compare `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` using PR-AUC, calibrate predicted probabilities, tune validation thresholds, and compute permutation feature importances.
4. **Live Early Warning Application:** Serve trained models through a FastAPI backend integrated with Open-Meteo Forecast/Flood APIs, GDACS/NASA EONET feeds, PostgreSQL/SQLite persistence, Alembic migrations, and a responsive React + TypeScript + Leaflet + Recharts UI.

---

## 4. System Architecture & Module Breakdown

| Layer | Technology / Module | Responsibility |
| --- | --- | --- |
| **Offline ML Pipeline** | `ml/src/validate_coordinates.py`, `ml/src/dataset_prep.py`, `ml/src/features.py`, `ml/src/train.py`, `ml/src/evaluate.py` | Candidate grid verification, chunked resumable API collection, leakage checks, model benchmarking, calibration, evaluation JSON & `joblib` export |
| **Backend API** | `backend/app/main.py`, `api/v1/{locations,weather,predictions,cyclones,alerts,models}.py` | REST endpoints, input validation (Pydantic v2), CORS, lifespan DB seeding, health & readiness diagnostics |
| **Backend Services** | `weather_service.py`, `cyclone_service.py`, `ml_service.py`, `alert_service.py`, `assessment_service.py` | Live Open-Meteo & GloFAS TTL caching, GDACS XML / NASA EONET parsers, feature parity transform, automated high/critical alert rules |
| **Database Layer** | SQLAlchemy 2.0 (`backend/app/models/disaster.py`), Alembic (`backend/alembic/`) | Stores `monitored_locations`, `risk_assessments`, `alert_events`, `cyclone_snapshots` on Supabase PostgreSQL or local SQLite fallback |
| **Frontend SPA** | React 18, TypeScript, Vite, Tailwind CSS, Leaflet (`react-leaflet`), Recharts, TanStack Query | Interactive world map, Multi-Hazard Predictor Lab (Live + Scenario Simulator), Cyclone Monitor, Alert Queue & History, ML Governance page |

---

## 5. Datasets & Provenance
1. **Open-Meteo Historical Weather & Forecast API (`CC BY 4.0`):** ERA5/ERA5-Land daily temperatures (`temperature_2m_max`, `temperature_2m_min`, `apparent_temperature_max`), precipitation totals/hours, wind speeds/gusts, and hourly relative humidity, MSL pressure, and soil moisture (`0–7 cm` in ERA5 archive; depth-weighted `0–1 cm`, `1–3 cm`, `3–9 cm` in live forecast).
2. **Open-Meteo Global Flood API (`CC BY 4.0`, Copernicus EMS GloFAS):** Daily river discharge (`river_discharge`, `mean`, `max`). Initial 42 candidates were audited for land soil-moisture mask and 16-year river variability (`>= 99%` non-null, `std >= 0.40 m³/s`, `p95 >= 1.00 m³/s`, `>= 50` unique values, `>= 95%` nonzero days), yielding curated monitoring cities across all inhabited continents.
3. **NOAA GHCN-Daily (`CC0-1.0`):** Selected physical surface stations (`by_station` CSVs) filtered by `Q_FLAG` with `-9999` mapped transparently to `NaN` (no silent zero imputation) to audit ERA5 temperature and rainfall agreement.
4. **GDACS 7-Day RSS & NASA EONET v3 API:** Live severe tropical storm bulletins (`eventtype=TC`) and satellite/best-track storm positions (`category=severeStorms`).

---

## 6. Risk Label Definitions & Algorithm Design

### 6.1 Flood Risk (`proxy_flood_risk_72h_label`)
- **Inputs (17 features):** Elevation, `precip_{1d,3d,7d,14d}`, precipitation hours, soil moisture mean/max, RH, pressure, present GloFAS discharge, 3-day mean discharge, 24h discharge delta, discharge anomaly ratio (`discharge / train_median`), and cyclic month encodings. Raw coordinates (`lat`, `lon`) are excluded to prevent spatial memorization.
- **Target Proxy:** Hydrological proxy equal to `1` when maximum GloFAS discharge in `t+1..t+3` meets `train_p95` accompanied by wetness gates (`precip_3d >= max(5.0 mm, train_p75)` or `soil_moisture >= max(0.10, train_p70)`), or reaches `train_p90` when both wet gates hold. Explicitly disclosed as a hydrological proxy rather than verified flood loss records.

### 6.2 Heavy Rainfall Risk (`heavy_rainfall_next_24h_label`)
- **Inputs (17 strictly lagged features):** Day-`t` temperatures, humidity mean/min, MSL pressure mean/min, 24h pressure drop, wind speed/gusts, `precip_{1d,3d}`, precipitation hours, soil moisture, elevation, regional wet threshold, and cyclic month terms.
- **Target:** Next-24h (`t+1`) rainfall exceeding `max(15.0 mm, train wet-day 95th percentile)`.

### 6.3 Heatwave Risk (`is_experimental_heatwave_day_target`)
- **Inputs (17 strictly `<= t` features):** Tmax, Tmin, apparent temperature, 3-day Tmax mean, Tmax anomaly vs. `train_baseline` day-of-year mean, humidity, wind, pressure, 7d rainfall sum, local thresholds, today's hot-day indicator, and trailing consecutive hot-day streak.
- **Target:** Experimental label equal to `1` when `t+1` lies inside a run of `>= 3` consecutive days where `Tmax >= max(train DOY +/-15d p90, 28.0°C)` and `Tmin >= max(train DOY +/-15d p50, 12.0°C)`.

### 6.4 Training, Calibration & Model Selection
For each hazard:
- Candidate estimators (`LogisticRegression` with median imputation + scaling + balanced weights; `RandomForestClassifier`; `HistGradientBoostingClassifier`) are wrapped in 3-fold `CalibratedClassifierCV(method="sigmoid")` strictly inside `training_eligible` (`geo_train` + `2010–2021`).
- Candidates are ranked strictly on `model_selection_eligible` (`geo_train` + `2022–2023`) PR-AUC, and F1 probability thresholds are tuned on `val`.
- Frozen models are evaluated once on unseen temporal (`2024–2025`) and spatial (`6 geo_holdout cities`) partitions.

---

## 7. Measured Dataset & Model Evaluation Results

### 7.1 Curated Full Dataset (`2010–2025`, 35 Global Locations)
- **Location Filtering (`39 -> 35` sites):** All 39 candidate coordinates passed 16-year continuity (`0` raw nulls, `0` duplicate/missing calendar dates across `2009-12-18..2026-01-03`) and ERA5 land soil-moisture validation. Four low-variability/ephemeral stations were excluded on 16-year GloFAS river flow checks (`Lahore_PK`, `HoChiMinh_VN`, `Niamey_NE`, `AddisAbaba_ET`), yielding **`29` geographic training sites + `6` unseen geographic holdout sites** (`Patna_IN`, `Bangkok_TH`, `Brazzaville_CG`, `London_UK`, `NewYork_US`, `Manaus_BR`) across all 8 regions.
- **Processed Dataset Sizes:**
  - `flood_risk_full.csv`: **`204,540` rows**, `18,378` positives (`8.985%`)
  - `heavy_rainfall_full.csv`: **`204,540` rows**, `4,041` positives (`1.976%`)
  - `heatwave_risk_full.csv`: **`204,540` rows**, `6,855` positives (`3.351%`)
  - `ghcn_reanalysis_comparison_full.csv`: **`81,816` rows** (`14` active GHCN comparison stations; `Manaus_BR` had `0` gauge records in `2010–2025`)
- **All 13 Leakage & Holdout Checks:** Passed (`all_leakage_checks_passed: true`).

### 7.2 Trained Model Benchmarks Across Holdout Splits

| Hazard Module | Selected Calibrated Model (Thr) | Validation (`2022–2023`, Geo-Train) | Temporal Test (`2024–2025`, Geo-Train) | Geographic Holdout (`6 Unseen Cities`, All Years) | Strict Spatio-Temporal (`6 Unseen Cities`, `2024–2025`) |
| --- | --- | --- | --- | --- | --- |
| **Flood Risk** (`72h` Proxy) | `HistGradientBoostingClassifier` (`0.24`) | ROC `0.9557`, PR-AUC `0.7197`, F1 `0.6521` | **ROC `0.9615`**, **PR-AUC `0.7740`**, F1 `0.6833` | ROC `0.9461`, PR-AUC `0.6705`, F1 `0.5354` | ROC `0.9645`, PR-AUC `0.7126`, F1 `0.4972` |
| **Heavy Rainfall** (`24h` Extreme) | `RandomForestClassifier` (`0.05`) | ROC `0.8039`, PR-AUC `0.0961`, F1 `0.1446`, Rec `0.3826` | **ROC `0.8174`**, **PR-AUC `0.1084`**, F1 `0.1658`, Rec `0.4106` | ROC `0.7632`, PR-AUC `0.0873`, F1 `0.1278` | ROC `0.7374`, PR-AUC `0.0793`, F1 `0.1032` |
| **Heatwave** (`24h` 3d-Persistence) | `HistGradientBoostingClassifier` (`0.20`) | ROC `0.9597`, PR-AUC `0.6376`, F1 `0.6296` | **ROC `0.9545`**, **PR-AUC `0.6766`**, F1 `0.6565` | ROC `0.9562`, PR-AUC `0.5381`, F1 `0.5714` | ROC `0.9315`, PR-AUC `0.5882`, F1 `0.6159` |

- **Top Physical Predictors (Permutation PR-AUC Importance):**
  - *Flood:* `river_discharge_anomaly_ratio` (`60.1%`), `elevation_m` (`11.6%`), `river_discharge_m3s` (`8.5%`), `precip_3d_sum_mm` (`8.2%`)
  - *Heavy Rainfall:* `precip_1d_mm_lag0` (`22.3%`), `precip_hours_lag0` (`16.1%`), `precip_3d_sum_mm_lag0` (`13.0%`), `rh_min_pct_lag0` (`11.1%`)
  - *Heatwave:* `hot_day_flag_obs` (`25.7%`), `temp_max_anomaly_vs_train_c` (`15.8%`), `temp_max_c` (`14.3%`), `apparent_temp_max_c` (`9.0%`)

### 7.3 Application Dashboard Screenshot
![Global Disaster Prediction Overview Dashboard](screenshots/dashboard_overview.png)

---

## 8. Software Verification & Testing
- **ML Pipeline Tests (`pytest ml/tests`):** Verified spatial leakage assertion guards, absence of future targets/coordinates in feature schemas, and end-to-end training + artifact serialization smoke checks.
- **Backend API Tests (`pytest backend/tests`):** Verified `/health`, `/api/v1/locations`, mocked live weather + flood assessment persistence, scenario simulation isolation, custom coordinate error handling (`502` on upstream outage), cyclone RSS/JSON parsing, alert creation/acknowledgement lifecycle, and loaded production `.joblib` inference.
- **Alembic Migrations:** Verified clean initial schema migration execution (`alembic upgrade head`).
- **Frontend Production Build:** Verified TypeScript type-checking and code-split Vite bundling (`tsc -b && vite build`).

---

## 9. Limitations & Ethical Disclosures
1. **Hydrological Proxy vs. Observed Impact:** Flood targets detect high river discharge combined with wet soil/rain rather than embankment breaches, urban drainage blockages, or civil damage reports.
2. **Grid Smoothing Bias:** ERA5 (`~9–25 km`) and GloFAS grid cells smooth localized convective cloudbursts compared to point rain gauges, visible in NOAA GHCN precipitation MAE checks.
3. **Experimental Heatwave Thresholds:** DOY statistical baselines identify unusual warmth persistence and are not official public-health heat advisories.
4. **Cyclone Feeds:** Tropical cyclone views rely directly on official GDACS and NASA EONET advisories rather than claiming ML cyclogenesis forecasting.

---

## 10. Future Enhancements & Conclusion
- **Future Enhancements:** Integrate verified flood-inundation catalogs (e.g., emergency declarations / satellite flood extents), add multi-model ensemble blending per Köppen-Geiger climate class, and incorporate real-time radar reflectivity nowcasting where openly licensed.
- **Conclusion:** The platform demonstrates a complete, transparent, anti-leakage AI & Data Science workflow—spanning automated multi-source ingestion, rigorous spatiotemporal evaluation, PostgreSQL/FastAPI engineering, and an interactive geographic early-warning UI.
