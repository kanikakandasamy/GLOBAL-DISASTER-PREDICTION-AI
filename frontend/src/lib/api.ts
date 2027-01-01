import axios from "axios";
import type {
  AlertEventRead,
  AlertsListResponse,
  AlertStatus,
  CyclonesLiveResponse,
  DashboardOverviewResponse,
  HealthResponse,
  LiveWeatherResponse,
  LocationsListResponse,
  ModelsStatusResponse,
  RiskAssessmentResponse,
  RiskHistoryResponse,
  ScenarioSimulationRequest,
} from "../types/api";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.toString().replace(/\/+$/, "") ||
  "http://localhost:8000/api/v1";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 25000,
});

export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>("/health");
  return data;
}

export async function fetchOverview(): Promise<DashboardOverviewResponse> {
  const { data } = await apiClient.get<DashboardOverviewResponse>("/overview");
  return data;
}

export async function fetchLocations(region?: string): Promise<LocationsListResponse> {
  const { data } = await apiClient.get<LocationsListResponse>("/locations", {
    params: region ? { region } : undefined,
  });
  return data;
}

export async function fetchLiveWeather(params: {
  location_id?: string;
  lat?: number;
  lon?: number;
}): Promise<LiveWeatherResponse> {
  const { data } = await apiClient.get<LiveWeatherResponse>("/weather/live", { params });
  return data;
}

export async function assessLiveRisk(payload: {
  location_id?: string;
  latitude?: number;
  longitude?: number;
  location_name?: string;
  save_history?: boolean;
}): Promise<RiskAssessmentResponse> {
  const { data } = await apiClient.post<RiskAssessmentResponse>("/predictions/assess", payload);
  return data;
}

export async function simulateScenarioRisk(
  payload: ScenarioSimulationRequest
): Promise<RiskAssessmentResponse> {
  const { data } = await apiClient.post<RiskAssessmentResponse>("/predictions/simulate", payload);
  return data;
}

export async function fetchPredictionHistory(limit = 30): Promise<RiskHistoryResponse> {
  const { data } = await apiClient.get<RiskHistoryResponse>("/predictions/history", {
    params: { limit },
  });
  return data;
}

export async function fetchLiveCyclones(bypass_cache = false): Promise<CyclonesLiveResponse> {
  const { data } = await apiClient.get<CyclonesLiveResponse>("/cyclones/live", {
    params: { bypass_cache },
  });
  return data;
}

export async function fetchAlerts(filters?: {
  status?: string;
  severity?: string;
  hazard_type?: string;
}): Promise<AlertsListResponse> {
  const { data } = await apiClient.get<AlertsListResponse>("/alerts", { params: filters });
  return data;
}

export async function updateAlertStatus(
  alertId: number,
  status: AlertStatus,
  acknowledged_note?: string
): Promise<AlertEventRead> {
  const { data } = await apiClient.patch<AlertEventRead>(`/alerts/${alertId}`, {
    status,
    acknowledged_note,
  });
  return data;
}

export async function fetchModelsStatus(): Promise<ModelsStatusResponse> {
  const { data } = await apiClient.get<ModelsStatusResponse>("/models/status");
  return data;
}
