export type RiskLevel = "Low" | "Moderate" | "High" | "Critical";
export type AssessmentMode = "live_assessment" | "scenario_simulation";
export type AlertStatus = "active" | "acknowledged" | "resolved";

export interface FeatureDriver {
  feature: string;
  label: string;
  value: number;
  unit: string;
  relative_importance: number;
}

export interface DataSourceProvenance {
  source_name: string;
  endpoint: string;
  retrieved_at_utc: string;
  data_kind: "observation_and_reanalysis" | "model_forecast" | "live_advisory_feed" | "user_simulation";
  freshness_note: string;
  attribution: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  database_backend: string;
  database_connected: boolean;
  ml_models_loaded: boolean;
  ml_mode: "trained_sklearn_models" | "prototype_heuristic_fallback";
  timestamp_utc: string;
}

export interface MonitoredLocation {
  location_id: string;
  name: string;
  country: string;
  region: string;
  climate_zone: string;
  latitude: number;
  longitude: number;
  elevation_m: number | null;
  ghcn_station_id: string | null;
  geo_holdout: boolean;
  active: boolean;
  baseline_summary_json: Record<string, unknown> | null;
  latest_assessment: {
    assessment_id: number;
    created_at: string;
    composite_risk_score: number;
    composite_risk_level: RiskLevel;
    flood_probability: number;
    rainfall_probability: number;
    heatwave_probability: number;
    flood_risk_level: RiskLevel;
    rainfall_risk_level: RiskLevel;
    heatwave_risk_level: RiskLevel;
  } | null;
}

export interface LocationsListResponse {
  total_count: number;
  geo_train_count: number;
  geo_holdout_count: number;
  regions: string[];
  locations: MonitoredLocation[];
}

export interface DailyWeatherFloodPoint {
  date: string;
  series_kind: "observed_recent" | "forecast_7d";
  temperature_2m_max: number | null;
  temperature_2m_min: number | null;
  apparent_temperature_max: number | null;
  precipitation_sum: number | null;
  precipitation_hours: number | null;
  wind_speed_10m_max: number | null;
  wind_gusts_10m_max: number | null;
  rh_mean_pct: number | null;
  rh_min_pct: number | null;
  pressure_msl_mean_hpa: number | null;
  pressure_msl_min_hpa: number | null;
  soil_moisture_0_7cm_mean: number | null;
  soil_moisture_0_7cm_max: number | null;
  river_discharge_m3s: number | null;
}

export interface LiveWeatherResponse {
  location_id: string | null;
  location_name: string;
  latitude: number;
  longitude: number;
  elevation_m: number | null;
  timezone: string;
  reference_date_utc: string;
  retrieved_at_utc: string;
  past_days_count: number;
  forecast_days_count: number;
  latest_observed: Record<string, unknown>;
  daily_series: DailyWeatherFloodPoint[];
  sources: DataSourceProvenance[];
}

export interface HazardPredictionDetail {
  hazard_type: string;
  probability: number;
  risk_score_pct: number;
  risk_level: RiskLevel;
  decision_threshold: number;
  model_name: string;
  is_prototype: boolean;
  horizon_label: string;
  label_definition_note: string;
  top_drivers: FeatureDriver[];
}

export interface RiskAssessmentResponse {
  assessment_id: number | null;
  created_at_utc: string;
  mode: AssessmentMode;
  location_id: string | null;
  location_name: string;
  latitude: number;
  longitude: number;
  elevation_m: number | null;
  observation_timestamp: string | null;
  model_is_prototype: boolean;
  composite_risk_score_pct: number;
  composite_risk_level: RiskLevel;
  primary_hazard: string;
  summary_advisory: string;
  flood: HazardPredictionDetail;
  heavy_rainfall: HazardPredictionDetail;
  heatwave: HazardPredictionDetail;
  alerts_generated_count: number;
  latest_telemetry: Record<string, unknown>;
  daily_series: DailyWeatherFloodPoint[];
  sources: DataSourceProvenance[];
  scientific_disclosures: string[];
}

export interface RiskAssessmentHistoryItem {
  id: number;
  created_at: string;
  location_id: string | null;
  location_name: string;
  latitude: number;
  longitude: number;
  mode: AssessmentMode;
  flood_probability: number;
  flood_risk_level: RiskLevel;
  rainfall_probability: number;
  rainfall_risk_level: RiskLevel;
  heatwave_probability: number;
  heatwave_risk_level: RiskLevel;
  composite_risk_score: number;
  composite_risk_level: RiskLevel;
  model_is_prototype: boolean;
  observation_timestamp: string | null;
}

export interface RiskHistoryResponse {
  total_records: number;
  items: RiskAssessmentHistoryItem[];
}

export interface CycloneTrackPoint {
  date: string | null;
  latitude: number;
  longitude: number;
  magnitude_value: number | null;
  magnitude_unit: string | null;
}

export interface CycloneEventRead {
  event_id: string;
  source: string;
  title: string;
  category: string;
  alert_level: string;
  latitude: number | null;
  longitude: number | null;
  published_at: string | null;
  updated_at: string | null;
  data_kind: string;
  is_observation_vs_forecast: string;
  source_url: string | null;
  description: string | null;
  severity_summary: string | null;
  track_points: CycloneTrackPoint[];
  metadata: Record<string, unknown>;
}

export interface CyclonesLiveResponse {
  retrieved_at_utc: string;
  feed_status: string;
  active_count: number;
  gdacs_count: number;
  nasa_eonet_count: number;
  feed_notes: string[];
  events: CycloneEventRead[];
  sources: DataSourceProvenance[];
}

export interface AlertEventRead {
  id: number;
  created_at: string;
  updated_at: string;
  assessment_id: number | null;
  location_id: string | null;
  location_name: string;
  latitude: number;
  longitude: number;
  hazard_type: string;
  severity: string;
  status: AlertStatus;
  probability_score: number | null;
  title: string;
  message: string;
  source_name: string;
  is_experimental_project_advisory: boolean;
  acknowledged_note: string | null;
}

export interface AlertsListResponse {
  total_count: number;
  active_count: number;
  critical_active_count: number;
  high_active_count: number;
  alerts: AlertEventRead[];
}

export interface DashboardOverviewResponse {
  generated_at_utc: string;
  monitored_locations_count: number;
  geo_holdout_count: number;
  total_assessments_run: number;
  active_alerts_count: number;
  critical_alerts_count: number;
  active_cyclones_count: number;
  ml_mode: string;
  latest_assessments: Array<{
    id: number;
    location_id: string | null;
    location_name: string;
    mode: AssessmentMode;
    composite_risk_score: number;
    composite_risk_level: RiskLevel;
    flood_probability: number;
    rainfall_probability: number;
    heatwave_probability: number;
    created_at: string;
  }>;
  recent_alerts: AlertEventRead[];
}

export interface ModelsStatusResponse {
  models_loaded: boolean;
  ml_mode: string;
  generated_at_utc: string | null;
  dataset_summary: Record<string, unknown>;
  hazards: Record<string, unknown>;
  ghcn_cross_validation: Record<string, unknown>;
  limitations_and_disclosures: string[];
  attributions: Record<string, string>;
}

export interface ScenarioSimulationRequest {
  location_name: string;
  latitude: number;
  longitude: number;
  elevation_m: number;
  month: number;
  temp_max_c: number;
  temp_min_c: number;
  apparent_temp_max_c: number;
  temp_max_3d_mean_c: number;
  temp_max_anomaly_vs_train_c: number;
  rh_mean_pct: number;
  rh_min_pct: number;
  pressure_msl_mean_hpa: number;
  pressure_msl_min_hpa: number;
  pressure_drop_24h_hpa: number;
  wind_speed_max_kmh: number;
  wind_gusts_max_kmh: number;
  precip_1d_mm: number;
  precip_3d_sum_mm: number;
  precip_7d_sum_mm: number;
  precip_14d_sum_mm: number;
  precip_hours: number;
  soil_moisture_0_7cm_mean: number;
  soil_moisture_0_7cm_max: number;
  river_discharge_m3s: number;
  river_discharge_max_m3s: number;
  river_discharge_3d_mean_m3s: number;
  river_discharge_change_1d_m3s: number;
  river_discharge_anomaly_ratio: number;
  consecutive_hot_days_to_date: number;
  hot_day_flag_obs: number;
  regional_heavy_rain_threshold_mm: number;
  heat_tmax_threshold_c: number;
  heat_tmin_threshold_c: number;
  save_history: boolean;
}

export interface BatchStationFailure {
  location_id: string | null;
  location_name: string;
  status_code: number;
  is_rate_limited: boolean;
  retry_after_seconds: number | null;
  error: string;
}

export interface BatchAssessmentResponse {
  total_requested: number;
  succeeded_count: number;
  failed_count: number;
  cache_hits_count: number;
  rate_limited: boolean;
  retry_after_seconds: number | null;
  results: RiskAssessmentResponse[];
  failures: BatchStationFailure[];
}
