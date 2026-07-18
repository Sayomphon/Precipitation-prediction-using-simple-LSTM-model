"""Configuration and contracts for the weekly panel forecasting pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any


REQUIRED_COLUMNS = (
    "Data.Precipitation",
    "Date.Full",
    "Date.Month",
    "Date.Week of",
    "Date.Year",
    "Station.City",
    "Station.Code",
    "Station.Location",
    "Station.State",
    "Data.Temperature.Avg Temp",
    "Data.Temperature.Max Temp",
    "Data.Temperature.Min Temp",
    "Data.Wind.Direction",
    "Data.Wind.Speed",
)

WEATHER_COLUMNS = (
    "Data.Temperature.Avg Temp",
    "Data.Temperature.Max Temp",
    "Data.Temperature.Min Temp",
    "Data.Wind.Direction",
    "Data.Wind.Speed",
)


@dataclass(frozen=True)
class RollingFold:
    name: str
    train_end_week: int
    validation_start_week: int
    validation_end_week: int
    evaluation_start_week: int
    evaluation_end_week: int


@dataclass(frozen=True)
class ExperimentConfig:
    """Single source of truth used by every Phase 0-4 component."""

    experiment_id: str = "BASE-001"
    forecast_horizon_weeks: int = 1
    lookback_weeks: int = 8
    station_key: str = "Station.Code"
    date_key: str = "Date.Full"
    target: str = "Data.Precipitation"
    random_seed: int = 42
    rain_threshold: float = 0.0
    heavy_rain_quantile: float = 0.90
    heavy_rain_secondary_quantile: float = 0.95
    max_weather_ffill_gap_weeks: int = 2
    precipitation_unit: str = "inch"
    temperature_unit: str = "degree_fahrenheit"
    wind_speed_unit: str = "mile_per_hour"
    wind_direction_unit: str = "10_degree_bin"
    wind_direction_multiplier_to_degrees: float = 10.0
    feature_version: str = "FEAT-005-v1"
    split_version: str = "SPLIT-2016-v1"
    pipeline_version: str = "phase-0-4-v1"
    reproducibility_tolerance: float = 1e-8
    qualification_mae_degradation_tolerance: float = 0.10
    bootstrap_iterations: int = 500
    development_start: str = "2016-01-03"
    train_end: str = "2016-09-04"
    validation_start: str = "2016-09-11"
    validation_end: str = "2016-10-30"
    final_test_start: str = "2016-11-06"
    final_test_end: str = "2016-12-25"
    spot_check_date: str = "2017-01-01"
    rolling_folds: tuple[RollingFold, ...] = field(
        default_factory=lambda: (
            RollingFold("fold_1", 28, 29, 32, 33, 36),
            RollingFold("fold_2", 32, 33, 36, 37, 40),
            RollingFold("fold_3", 36, 37, 40, 41, 44),
        )
    )

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Z][A-Z0-9-]*-\d{3}", self.experiment_id):
            raise ValueError(
                "experiment_id must follow the convention PREFIX-NNN, e.g. BASE-001"
            )
        if self.forecast_horizon_weeks != 1:
            raise ValueError("Phase 0-4 supports the fixed one-week forecast horizon only")
        if self.lookback_weeks < 1:
            raise ValueError("lookback_weeks must be positive")
        if not 0 < self.heavy_rain_quantile < 1:
            raise ValueError("heavy_rain_quantile must be between zero and one")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["rolling_folds"] = [asdict(fold) for fold in self.rolling_folds]
        return result


def data_contract(config: ExperimentConfig) -> list[dict[str, Any]]:
    """Return the explicit schema and unit contract.

    Units are sourced from the CORGIS Weather dataset documentation rather than
    inferred from column names. Wind direction is stored as 0-36 ten-degree bins
    in this extract and converted to degrees before cyclical encoding.
    """

    contracts = {
        "Data.Precipitation": ("float", config.precipitation_unit, False, ">= 0"),
        "Date.Full": ("datetime", "weekly Sunday", False, "parseable date"),
        "Date.Month": ("integer", "month 1-12", False, "consistent with Date.Full"),
        "Date.Week of": (
            "integer",
            "day of month",
            False,
            "consistent with Date.Full.day",
        ),
        "Date.Year": ("integer", "calendar year", False, "consistent with Date.Full"),
        "Station.City": ("string", "category", False, "non-empty"),
        "Station.Code": ("string", "station identifier", False, "non-empty"),
        "Station.Location": ("string", "category", False, "non-empty"),
        "Station.State": ("string", "category", False, "non-empty"),
        "Data.Temperature.Avg Temp": (
            "float",
            config.temperature_unit,
            True,
            "min <= avg <= max",
        ),
        "Data.Temperature.Max Temp": (
            "float",
            config.temperature_unit,
            True,
            "max >= avg",
        ),
        "Data.Temperature.Min Temp": (
            "float",
            config.temperature_unit,
            True,
            "min <= avg",
        ),
        "Data.Wind.Direction": (
            "float",
            config.wind_direction_unit,
            True,
            "0-36 before conversion",
        ),
        "Data.Wind.Speed": (
            "float",
            config.wind_speed_unit,
            True,
            ">= 0",
        ),
    }
    return [
        {
            "field": field_name,
            "dtype": spec[0],
            "unit_or_semantics": spec[1],
            "nullable": spec[2],
            "validation_rule": spec[3],
            "role": (
                "target"
                if field_name == config.target
                else "entity"
                if field_name == config.station_key
                else "event_time"
                if field_name == config.date_key
                else "source_feature_or_metadata"
            ),
        }
        for field_name, spec in contracts.items()
    ]


def default_output_dir(config: ExperimentConfig) -> Path:
    return Path("artifacts") / "phase_0_4" / config.experiment_id
