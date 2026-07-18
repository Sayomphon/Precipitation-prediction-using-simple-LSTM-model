"""Causal feature engineering and feature governance registry."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import ExperimentConfig, WEATHER_COLUMNS


WEATHER_SLUGS = {
    "Data.Temperature.Avg Temp": "avg_temp",
    "Data.Temperature.Max Temp": "max_temp",
    "Data.Temperature.Min Temp": "min_temp",
    "Data.Wind.Direction": "wind_direction",
    "Data.Wind.Speed": "wind_speed",
}

SEQUENCE_FEATURES = (
    "observed_precipitation",
    "observed_avg_temp",
    "observed_max_temp",
    "observed_min_temp",
    "observed_wind_speed",
    "observed_wind_dir_sin",
    "observed_wind_dir_cos",
    "observed_week_of_year_sin",
    "observed_week_of_year_cos",
    "weather_missing_count",
    "station_coverage_ratio_to_date",
)


def _rolling(
    values: pd.Series,
    station: pd.Series,
    window: int,
    operation: str,
) -> pd.Series:
    grouped = values.groupby(station, sort=False)
    if operation == "mean":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).mean())
    if operation == "std":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).std())
    if operation == "max":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).max())
    if operation == "median":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).median())
    if operation == "q25":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).quantile(0.25))
    if operation == "q75":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).quantile(0.75))
    if operation == "sum":
        return grouped.transform(lambda series: series.rolling(window, min_periods=window).sum())
    raise ValueError(f"Unsupported rolling operation: {operation}")


def _weeks_since_last_wet(
    precipitation: pd.Series,
    station: pd.Series,
    threshold: float,
) -> pd.Series:
    position = precipitation.groupby(station, sort=False).cumcount().astype(float)
    wet_position = position.where(precipitation.gt(threshold))
    last_wet_through_current = wet_position.groupby(station, sort=False).ffill()
    last_wet_before_current = last_wet_through_current.groupby(station, sort=False).shift(1)
    return position - last_wet_before_current


def _registry_row(
    feature: str,
    group: str,
    sources: Iterable[str],
    lookback: str,
    availability: str,
    fit_scope: str,
    risk: str,
    version: str,
    note: str = "",
) -> dict[str, Any]:
    return {
        "feature_name": feature,
        "feature_group": group,
        "source_columns": ", ".join(sources),
        "lookback": lookback,
        "available_at_inference": availability,
        "fit_scope": fit_scope,
        "leakage_risk": risk,
        "enabled_version": version,
        "note": note,
    }


def build_causal_features(
    panel: pd.DataFrame, config: ExperimentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build features whose values are available at the forecast origin.

    Rows represent candidate target weeks. Any target-dependent statistic is
    shifted within station before rolling/expanding. ``observed_*`` columns are
    only permitted inside historical sequence windows; they are excluded from
    tabular target-row baselines.
    """

    data = panel.copy().sort_values([config.station_key, config.date_key]).reset_index(drop=True)
    station = data[config.station_key]
    registry: list[dict[str, Any]] = []

    raw_missing = data[list(WEATHER_COLUMNS)].isna()
    invalid_wind = ~data["Data.Wind.Direction"].between(0, 36, inclusive="both")
    data.loc[invalid_wind, "Data.Wind.Direction"] = np.nan
    raw_missing.loc[invalid_wind, "Data.Wind.Direction"] = True
    negative_wind = data["Data.Wind.Speed"] < 0
    data.loc[negative_wind, "Data.Wind.Speed"] = np.nan
    raw_missing.loc[negative_wind, "Data.Wind.Speed"] = True

    invalid_temperature = ~(
        data["Data.Temperature.Min Temp"] <= data["Data.Temperature.Avg Temp"]
    ) | ~(
        data["Data.Temperature.Avg Temp"] <= data["Data.Temperature.Max Temp"]
    )
    temperature_columns = [
        "Data.Temperature.Avg Temp",
        "Data.Temperature.Max Temp",
        "Data.Temperature.Min Temp",
    ]
    data.loc[invalid_temperature, temperature_columns] = np.nan
    raw_missing.loc[invalid_temperature, temperature_columns] = True

    for column in WEATHER_COLUMNS:
        data[column] = data.groupby(config.station_key, sort=False)[column].ffill(
            limit=config.max_weather_ffill_gap_weeks
        )

    date = data[config.date_key]
    iso_week = date.dt.isocalendar().week.astype(float)
    data["target_week_of_year_sin"] = np.sin(2 * np.pi * iso_week / 52.1775)
    data["target_week_of_year_cos"] = np.cos(2 * np.pi * iso_week / 52.1775)
    data["target_month_sin"] = np.sin(2 * np.pi * date.dt.month / 12)
    data["target_month_cos"] = np.cos(2 * np.pi * date.dt.month / 12)
    data["target_quarter"] = date.dt.quarter.astype(float)
    data["target_season_code"] = ((date.dt.month % 12) // 3).astype(float)
    for feature in (
        "target_week_of_year_sin",
        "target_week_of_year_cos",
        "target_month_sin",
        "target_month_cos",
        "target_quarter",
        "target_season_code",
    ):
        registry.append(
            _registry_row(
                feature,
                "calendar",
                [config.date_key],
                "target week",
                "yes; target calendar is known in advance",
                "transform-only",
                "Low",
                "FEAT-001",
            )
        )

    precip_group = data.groupby(config.station_key, sort=False)[config.target]
    for lag in (1, 2, 3, 4, 8, 13):
        feature = f"precip_lag_{lag}"
        data[feature] = precip_group.shift(lag)
        registry.append(
            _registry_row(
                feature,
                "precipitation_lags",
                [config.target],
                f"{lag} week(s)",
                "yes",
                "transform-only",
                "Low",
                "FEAT-002",
            )
        )

    shifted_precip = precip_group.shift(1)
    for window in (4, 8, 13):
        q25 = _rolling(shifted_precip, station, window, "q25")
        q75 = _rolling(shifted_precip, station, window, "q75")
        operations = {
            "mean": _rolling(shifted_precip, station, window, "mean"),
            "std": _rolling(shifted_precip, station, window, "std"),
            "max": _rolling(shifted_precip, station, window, "max"),
            "median": _rolling(shifted_precip, station, window, "median"),
            "iqr": q75 - q25,
            "wet_count": _rolling(
                (shifted_precip > config.rain_threshold).astype(float), station, window, "sum"
            ),
        }
        for operation, values in operations.items():
            feature = f"precip_rolling_{window}_{operation}"
            data[feature] = values
            registry.append(
                _registry_row(
                    feature,
                    "precipitation_rolling",
                    [config.target],
                    f"shift(1) then {window}-week {operation}",
                    "yes",
                    "transform-only",
                    "Low",
                    "FEAT-003",
                    "Rolling operation is always preceded by shift(1).",
                )
            )
    data["weeks_since_last_rain"] = _weeks_since_last_wet(
        data[config.target], station, config.rain_threshold
    )
    data["precip_trend_4_vs_13"] = (
        data["precip_rolling_4_mean"] - data["precip_rolling_13_mean"]
    )
    for feature, lookback in (
        ("weeks_since_last_rain", "all prior weeks"),
        ("precip_trend_4_vs_13", "shifted rolling 4 vs 13 weeks"),
    ):
        registry.append(
            _registry_row(
                feature,
                "precipitation_rolling",
                [config.target],
                lookback,
                "yes",
                "transform-only",
                "Low",
                "FEAT-003",
            )
        )

    for column in temperature_columns + ["Data.Wind.Speed"]:
        slug = WEATHER_SLUGS[column]
        grouped = data.groupby(config.station_key, sort=False)[column]
        for lag in (1, 2, 4):
            feature = f"{slug}_lag_{lag}"
            data[feature] = grouped.shift(lag)
            registry.append(
                _registry_row(
                    feature,
                    "lagged_weather",
                    [column],
                    f"{lag} week(s)",
                    "yes; observed weather is lagged",
                    "transform-only",
                    "Low",
                    "FEAT-004",
                )
            )

    wind_degrees = data["Data.Wind.Direction"] * config.wind_direction_multiplier_to_degrees
    wind_sin = np.sin(np.deg2rad(wind_degrees))
    wind_cos = np.cos(np.deg2rad(wind_degrees))
    for component, values in (("sin", wind_sin), ("cos", wind_cos)):
        for lag in (1, 2):
            feature = f"wind_dir_{component}_lag_{lag}"
            data[feature] = values.groupby(station, sort=False).shift(lag)
            registry.append(
                _registry_row(
                    feature,
                    "lagged_weather",
                    ["Data.Wind.Direction"],
                    f"{lag} week(s)",
                    "yes; observed weather is lagged",
                    "transform-only",
                    "Low",
                    "FEAT-004",
                    "0-36 source bins are multiplied by 10 before encoding.",
                )
            )

    temp_range = data["Data.Temperature.Max Temp"] - data["Data.Temperature.Min Temp"]
    for lag in (1, 2, 4):
        feature = f"temp_range_lag_{lag}"
        data[feature] = temp_range.groupby(station, sort=False).shift(lag)
        registry.append(
            _registry_row(
                feature,
                "lagged_weather",
                ["Data.Temperature.Max Temp", "Data.Temperature.Min Temp"],
                f"{lag} week(s)",
                "yes",
                "transform-only",
                "Low",
                "FEAT-004",
            )
        )

    for column in ("Data.Temperature.Avg Temp", "Data.Wind.Speed"):
        slug = WEATHER_SLUGS[column]
        shifted = data.groupby(config.station_key, sort=False)[column].shift(1)
        for window in (4, 8):
            feature = f"{slug}_rolling_{window}_mean"
            data[feature] = _rolling(shifted, station, window, "mean")
            registry.append(
                _registry_row(
                    feature,
                    "lagged_weather",
                    [column],
                    f"shift(1) then {window}-week mean",
                    "yes",
                    "transform-only",
                    "Low",
                    "FEAT-004",
                )
            )
        anomaly = f"{slug}_anomaly_8"
        data[anomaly] = data[f"{slug}_lag_1"] - data[f"{slug}_rolling_8_mean"]
        registry.append(
            _registry_row(
                anomaly,
                "lagged_weather",
                [column],
                "lag 1 minus shifted 8-week mean",
                "yes",
                "transform-only",
                "Low",
                "FEAT-004",
            )
        )

    shifted = precip_group.shift(1)
    data["station_precip_expanding_mean"] = shifted.groupby(station, sort=False).transform(
        lambda series: series.expanding(min_periods=4).mean()
    )
    data["station_precip_expanding_median"] = shifted.groupby(station, sort=False).transform(
        lambda series: series.expanding(min_periods=4).median()
    )
    shifted_wet = (shifted > config.rain_threshold).astype(float)
    data["station_wet_expanding_frequency"] = shifted_wet.groupby(
        station, sort=False
    ).transform(lambda series: series.expanding(min_periods=4).mean())
    for feature, statistic in (
        ("station_precip_expanding_mean", "mean"),
        ("station_precip_expanding_median", "median"),
        ("station_wet_expanding_frequency", "wet-week frequency"),
    ):
        registry.append(
            _registry_row(
                feature,
                "station_context",
                [config.station_key, config.target],
                f"shifted expanding {statistic}",
                "yes",
                "transform-only; causal expanding",
                "Medium",
                "FEAT-005",
            )
        )

    first_date = data.groupby(config.station_key, sort=False)[config.date_key].transform("min")
    expected_weeks = ((date - first_date).dt.days // 7 + 1).clip(lower=1)
    observed_weeks = data.groupby(config.station_key, sort=False).cumcount() + 1
    data["station_coverage_ratio_to_date"] = observed_weeks / expected_weeks
    source_gap = data.groupby(config.station_key, sort=False)[config.date_key].diff().dt.days / 7
    data["gap_length_weeks_lag_1"] = source_gap.groupby(station, sort=False).shift(1)
    data["weather_missing_count"] = raw_missing.sum(axis=1).astype(float)
    data["weather_missing_count_lag_1"] = data.groupby(config.station_key, sort=False)[
        "weather_missing_count"
    ].shift(1)
    for column in WEATHER_COLUMNS:
        slug = WEATHER_SLUGS[column]
        feature = f"{slug}_missing_lag_1"
        data[feature] = raw_missing[column].astype(float).groupby(station, sort=False).shift(1)
        registry.append(
            _registry_row(
                feature,
                "quality",
                [column],
                "1 week",
                "yes",
                "transform-only",
                "Low",
                "FEAT-005",
            )
        )
    for feature, sources in (
        ("station_coverage_ratio_to_date", [config.station_key, config.date_key]),
        ("gap_length_weeks_lag_1", [config.date_key]),
        ("weather_missing_count_lag_1", list(WEATHER_COLUMNS)),
    ):
        registry.append(
            _registry_row(
                feature,
                "quality",
                sources,
                "history through forecast origin",
                "yes",
                "transform-only",
                "Low",
                "FEAT-005",
            )
        )

    data["observed_precipitation"] = data[config.target]
    data["observed_avg_temp"] = data["Data.Temperature.Avg Temp"]
    data["observed_max_temp"] = data["Data.Temperature.Max Temp"]
    data["observed_min_temp"] = data["Data.Temperature.Min Temp"]
    data["observed_wind_speed"] = data["Data.Wind.Speed"]
    data["observed_wind_dir_sin"] = wind_sin
    data["observed_wind_dir_cos"] = wind_cos
    data["observed_week_of_year_sin"] = data["target_week_of_year_sin"]
    data["observed_week_of_year_cos"] = data["target_week_of_year_cos"]
    for feature in SEQUENCE_FEATURES:
        if feature in {"weather_missing_count", "station_coverage_ratio_to_date"}:
            continue
        registry.append(
            _registry_row(
                feature,
                "sequence_history",
                [config.target] if feature == "observed_precipitation" else list(WEATHER_COLUMNS),
                "historical input timestep only",
                "yes at the historical timestep; target row is excluded",
                "transform-only",
                "Medium" if feature == "observed_precipitation" else "Low",
                "FEAT-001",
                "Never use this value from the target-week row.",
            )
        )

    registry_frame = pd.DataFrame(registry).drop_duplicates("feature_name", keep="first")
    return data, registry_frame


def ablation_feature_sets(registry: pd.DataFrame) -> dict[str, list[str]]:
    groups = {
        group: registry.loc[registry["feature_group"] == group, "feature_name"].tolist()
        for group in registry["feature_group"].unique()
    }
    calendar = groups.get("calendar", [])
    precip_lags = groups.get("precipitation_lags", [])
    precip_rolling = groups.get("precipitation_rolling", [])
    weather = groups.get("lagged_weather", [])
    station = groups.get("station_context", []) + groups.get("quality", [])
    return {
        "FEAT-001": calendar,
        "FEAT-002": calendar + precip_lags,
        "FEAT-003": calendar + precip_lags + precip_rolling,
        "FEAT-004": calendar + precip_lags + precip_rolling + weather,
        "FEAT-005": calendar + precip_lags + precip_rolling + weather + station,
    }


def _population_stability_index(train: pd.Series, other: pd.Series) -> float:
    train = train.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    other = other.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(train) < 2 or len(other) < 2 or train.nunique() < 2:
        return float("nan")
    quantiles = np.unique(train.quantile(np.linspace(0, 1, 11)).to_numpy())
    if len(quantiles) < 3:
        return float("nan")
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    train_bins = pd.cut(train, bins=quantiles, include_lowest=True)
    other_bins = pd.cut(other, bins=quantiles, include_lowest=True)
    train_pct = train_bins.value_counts(normalize=True, sort=False).clip(lower=1e-6)
    other_pct = (
        other_bins.value_counts(normalize=True, sort=False)
        .reindex(train_pct.index, fill_value=1e-6)
        .clip(lower=1e-6)
    )
    return float(((other_pct - train_pct) * np.log(other_pct / train_pct)).sum())


def feature_drift_report(
    modeling_data: pd.DataFrame,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    train = modeling_data.loc[modeling_data["split"] == "train"]
    rows: list[dict[str, Any]] = []
    for split in ("validation", "final_test", "spot_check_2017"):
        other = modeling_data.loc[modeling_data["split"] == split]
        for feature in feature_columns:
            train_values = pd.to_numeric(train[feature], errors="coerce")
            other_values = pd.to_numeric(other[feature], errors="coerce")
            train_std = train_values.std()
            standardized_mean_difference = (
                float((other_values.mean() - train_values.mean()) / train_std)
                if pd.notna(train_std) and train_std > 0
                else float("nan")
            )
            rows.append(
                {
                    "feature_name": feature,
                    "comparison_split": split,
                    "train_mean": train_values.mean(),
                    "comparison_mean": other_values.mean(),
                    "train_std": train_std,
                    "comparison_std": other_values.std(),
                    "train_missing_rate": train_values.isna().mean(),
                    "comparison_missing_rate": other_values.isna().mean(),
                    "standardized_mean_difference": standardized_mean_difference,
                    "psi": _population_stability_index(train_values, other_values),
                }
            )
    return pd.DataFrame(rows)
