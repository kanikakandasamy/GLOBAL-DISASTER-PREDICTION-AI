# Deployment Guide — Global Disaster Prediction & Early Warning System

This guide explains how to deploy the three components of the platform (`Supabase PostgreSQL` + `FastAPI Backend` + `React/Vite Frontend`) cleanly without exposing credentials.

---

## 1. Database Setup (Supabase PostgreSQL)

1. Create a Supabase project and copy the **Session / Direct PostgreSQL connection string** (`postgresql://postgres:[PASSWORD]@db.[REF].supabase.co:5432/postgres`).
2. Append `?sslmode=require` and keep this value **strictly** in host secret managers / local `.env` (never commit `.env` to GitHub).
3. Run Alembic schema migrations once against your Supabase PostgreSQL instance:
   ```powershell
   $env:DATABASE_URL="postgresql+psycopg://postgres:PASSWORD@HOST:5432/postgres?sslmode=require"
   .\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
   ```
   *(If `DATABASE_URL` is omitted locally, the backend safely falls back to a local SQLite file `backend/local_disaster_ew.db` for standalone offline/classroom demos.)*

---

## 2. Backend Deployment (Render Docker Web Service)

A pre-configured blueprint is included at [render.yaml](../render.yaml) pointing to [backend/Dockerfile](../backend/Dockerfile).

1. Connect `kanikakandasamy/GLOBAL-DISASTER-PREDICTION-AI` in Render (`New +` -> `Blueprint` or `Web Service`).
2. Settings:
   - **Root Directory:** `backend`
   - **Runtime:** Docker (`./Dockerfile`)
   - **Health Check Path:** `/health`
3. Configure Secret Environment Variables in Render:
   - `DATABASE_URL`: Supabase PostgreSQL connection string
   - `BACKEND_CORS_ORIGINS`: Your live frontend origin (e.g. `https://global-disaster-prediction-ai.vercel.app`)
   - `ENVIRONMENT`: `production`
   - `DEBUG`: `false`
   - `CACHE_TTL_SECONDS`: `600`
4. Verify after deploy:
   - `GET https://<your-render-url>/health` returns `"status": "ok"`, `"database_connected": true`, and `"ml_models_loaded": true`.

---

## 3. Frontend Deployment (Vercel Static SPA)

[frontend/vercel.json](../frontend/vercel.json) configures SPA client-side route rewrites (`/* -> /index.html`).

1. Import `kanikakandasamy/GLOBAL-DISASTER-PREDICTION-AI` in Vercel.
2. Settings:
   - **Framework Preset:** Vite
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Configure Environment Variable in Vercel:
   - `VITE_API_BASE_URL`: `https://<your-render-url>/api/v1`
4. Update Render's `BACKEND_CORS_ORIGINS` to include the exact `https://*.vercel.app` origin and trigger a redeploy/verify CORS headers.

---

## 4. Verification Checklist After Public Deployment

- [ ] `/health` reports `"database_backend": "postgresql"`, `"database_connected": true`, and `"ml_models_loaded": true`
- [ ] Global Map loads all curated monitoring stations and executes live Open-Meteo + GloFAS predictions
- [ ] Predictor Lab executes both Live Station inference and Scenario Simulation cleanly
- [ ] Cyclone Monitor renders live GDACS & NASA EONET feed status and timestamps
- [ ] Alerts & History persists predictions and status updates across browser refreshes
