from dataclasses import dataclass
from typing import Literal

HazardKey = Literal["flood", "heavy_rainfall", "heatwave"]


@dataclass(frozen=True)
class HazardDatasetSpec:
    """Schema specification for one supervised disaster risk module."""

    hazard_key: HazardKey
    pilot_filename: str
    full_filename: str
    date_column: str
    target_column: str
    feature_columns: tuple[str, ...]
    horizon_label: str
    label_definition_note: str


HAZARD_SPECS: dict[HazardKey, HazardDatasetSpec] = {
    "flood": HazardDatasetSpec(
        hazard_key="flood",
        pilot_filename="flood_risk_pilot.csv",
        full_filename="flood_risk_full.csv",
        date_column="date",
        target_column="proxy_flood_risk_72h_label",
        feature_columns=(
            "elevation_m",
            "precip_1d_mm",
            "precip_3d_sum_mm",
            "precip_7d_sum_mm",
            "precip_14d_sum_mm",
            "precipitation_hours",
            "soil_moisture_0_7cm_mean",
            "soil_moisture_0_7cm_max",
            "rh_mean_pct",
            "pressure_msl_mean_hpa",
            "river_discharge_m3s",
            "river_discharge_max_m3s",
            "river_discharge_3d_mean_m3s",
            "river_discharge_change_1d_m3s",
            "river_discharge_anomaly_ratio",
            "month_sin",
            "month_cos",
        ),
        horizon_label="Next 72h (GloFAS hydrological extreme proxy)",
        label_definition_note=(
            "Hydrological proxy label derived from 2010-2021 GloFAS discharge percentiles "
            "plus physical precipitation/soil-moisture gates; not verified historical flood records."
        ),
    ),
    "heavy_rainfall": HazardDatasetSpec(
        hazard_key="heavy_rainfall",
        pilot_filename="heavy_rainfall_pilot.csv",
        full_filename="heavy_rainfall_full.csv",
        date_column="obs_date",
        target_column="heavy_rainfall_next_24h_label",
        feature_columns=(
            "elevation_m",
            "temp_max_c_lag0",
            "temp_min_c_lag0",
            "rh_mean_pct_lag0",
            "rh_min_pct_lag0",
            "pressure_msl_mean_hpa_lag0",
            "pressure_msl_min_hpa_lag0",
            "pressure_drop_24h_hpa",
            "wind_speed_max_kmh_lag0",
            "wind_gusts_max_kmh_lag0",
            "precip_1d_mm_lag0",
            "precip_3d_sum_mm_lag0",
            "precip_hours_lag0",
            "soil_moisture_0_7cm_mean_lag0",
            "month_sin",
            "month_cos",
            "regional_heavy_rain_threshold_mm",
        ),
        horizon_label="Next 24h",
        label_definition_note=(
            "Strictly lagged day-t meteorology predicting whether day-(t+1) precipitation "
            "meets or exceeds max(15.0 mm, location train wet-day 95th percentile)."
        ),
    ),
    "heatwave": HazardDatasetSpec(
        hazard_key="heatwave",
        pilot_filename="heatwave_risk_pilot.csv",
        full_filename="heatwave_risk_full.csv",
        date_column="obs_date",
        target_column="is_experimental_heatwave_day_target",
        feature_columns=(
            "elevation_m",
            "temp_max_c",
            "temp_min_c",
            "apparent_temp_max_c",
            "temp_max_3d_mean_c",
            "temp_max_anomaly_vs_train_c",
            "rh_mean_pct",
            "rh_min_pct",
            "wind_speed_10m_max",
            "pressure_msl_mean_hpa",
            "precip_7d_sum_mm",
            "hot_day_flag_obs",
            "consecutive_hot_days_to_date",
            "heat_tmax_threshold_c",
            "heat_tmin_threshold_c",
            "month_sin",
            "month_cos",
        ),
        horizon_label="Next 24h (3-day persistence run)",
        label_definition_note=(
            "Experimental meteorological persistence label (day t+1 inside >=3 consecutive hot days "
            "above DOY p90 Tmax & DOY p50 Tmin floors); not an official civil heatwave warning."
        ),
    ),
}
