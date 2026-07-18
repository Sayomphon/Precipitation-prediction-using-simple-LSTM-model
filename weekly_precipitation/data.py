"""Schema validation, panel audit and temporal split manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import ExperimentConfig, REQUIRED_COLUMNS, WEATHER_COLUMNS


NUMERIC_COLUMNS = (
    "Data.Precipitation",
    "Date.Month",
    "Date.Week of",
    "Date.Year",
    "Data.Temperature.Avg Temp",
    "Data.Temperature.Max Temp",
    "Data.Temperature.Min Temp",
    "Data.Wind.Direction",
    "Data.Wind.Speed",
)


class SchemaValidationError(ValueError):
    pass


@dataclass
class AuditResult:
    data: pd.DataFrame
    summary: dict[str, Any]
    issues: pd.DataFrame
    row_exclusions: pd.DataFrame


def assign_fixed_split(dates: pd.Series, config: ExperimentConfig) -> pd.Series:
    dates = pd.to_datetime(dates)
    train_end = pd.Timestamp(config.train_end)
    val_start = pd.Timestamp(config.validation_start)
    val_end = pd.Timestamp(config.validation_end)
    test_start = pd.Timestamp(config.final_test_start)
    test_end = pd.Timestamp(config.final_test_end)
    spot = pd.Timestamp(config.spot_check_date)

    choices = [
        dates <= train_end,
        dates.between(val_start, val_end),
        dates.between(test_start, test_end),
        dates == spot,
    ]
    labels = ["train", "validation", "final_test", "spot_check_2017"]
    return pd.Series(np.select(choices, labels, default="unassigned"), index=dates.index)


def _issue(metric: str, value: Any, severity: str, detail: str) -> dict[str, Any]:
    return {"metric": metric, "value": value, "severity": severity, "detail": detail}


def load_and_audit(path: str, config: ExperimentConfig) -> AuditResult:
    raw = pd.read_csv(path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise SchemaValidationError(f"Missing required columns: {missing_columns}")

    data = raw.loc[:, list(REQUIRED_COLUMNS)].copy()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    parsed_dates = pd.to_datetime(data[config.date_key], errors="coerce")
    date_parse_failure = parsed_dates.isna()
    data[config.date_key] = parsed_dates

    duplicate_mask = data.duplicated([config.station_key, config.date_key], keep=False)
    negative_precip_mask = data[config.target] < 0
    empty_station_mask = data[config.station_key].isna() | (
        data[config.station_key].astype(str).str.strip() == ""
    )

    exclusion_rows: list[pd.DataFrame] = []
    for mask, reason in (
        (date_parse_failure, "unparseable_date"),
        (duplicate_mask, "duplicate_station_week"),
        (negative_precip_mask, "negative_precipitation"),
        (empty_station_mask, "missing_station_code"),
        (data[config.target].isna(), "missing_target"),
    ):
        if mask.any():
            excluded = data.loc[mask, [config.station_key, config.date_key]].copy()
            excluded["reason_code"] = reason
            exclusion_rows.append(excluded)

    invalid_row_mask = (
        date_parse_failure
        | duplicate_mask
        | negative_precip_mask
        | empty_station_mask
        | data[config.target].isna()
    )
    clean = data.loc[~invalid_row_mask].copy()
    clean.sort_values([config.station_key, config.date_key], inplace=True)
    clean.reset_index(drop=True, inplace=True)

    date_year_mismatch = clean["Date.Year"].ne(clean[config.date_key].dt.year)
    date_month_mismatch = clean["Date.Month"].ne(clean[config.date_key].dt.month)
    date_week_of_mismatch = clean["Date.Week of"].ne(clean[config.date_key].dt.day)
    invalid_wind_direction = ~clean["Data.Wind.Direction"].between(0, 36, inclusive="both")
    negative_wind = clean["Data.Wind.Speed"] < 0
    invalid_temperature_order = ~(
        clean["Data.Temperature.Min Temp"]
        <= clean["Data.Temperature.Avg Temp"]
    ) | ~(
        clean["Data.Temperature.Avg Temp"]
        <= clean["Data.Temperature.Max Temp"]
    )

    gaps = clean.groupby(config.station_key, sort=False)[config.date_key].diff().dt.days
    non_weekly_gap = gaps.notna() & gaps.ne(7)
    station_counts = clean.groupby(config.station_key).size()
    unique_weeks = clean[config.date_key].nunique()
    expected_station_weeks = clean[config.station_key].nunique() * unique_weeks

    issues = pd.DataFrame(
        [
            _issue("date_parse_failures", int(date_parse_failure.sum()), "error", "Date.Full must parse"),
            _issue("duplicate_station_weeks", int(duplicate_mask.sum()), "error", "Key must be unique"),
            _issue("negative_precipitation", int(negative_precip_mask.sum()), "error", "Target cannot be negative"),
            _issue("date_year_mismatch", int(date_year_mismatch.sum()), "error", "Date.Year mismatch"),
            _issue("date_month_mismatch", int(date_month_mismatch.sum()), "error", "Date.Month mismatch"),
            _issue("date_week_of_mismatch", int(date_week_of_mismatch.sum()), "error", "Date.Week of is day-of-month"),
            _issue("invalid_wind_direction", int(invalid_wind_direction.sum()), "warning", "Expected 0-36 ten-degree bins"),
            _issue("negative_wind_speed", int(negative_wind.sum()), "warning", "Wind speed cannot be negative"),
            _issue("invalid_temperature_order", int(invalid_temperature_order.sum()), "warning", "Expected min <= avg <= max"),
            _issue("non_weekly_station_gaps", int(non_weekly_gap.sum()), "warning", "Station interval differs from 7 days"),
            _issue("missing_weather_values", int(clean[list(WEATHER_COLUMNS)].isna().sum().sum()), "warning", "Causal imputation policy applies"),
        ]
    )

    summary = {
        "rows_raw": int(len(raw)),
        "rows_valid": int(len(clean)),
        "rows_excluded": int(invalid_row_mask.sum()),
        "stations": int(clean[config.station_key].nunique()),
        "unique_weeks": int(unique_weeks),
        "date_min": clean[config.date_key].min().date().isoformat(),
        "date_max": clean[config.date_key].max().date().isoformat(),
        "expected_station_week_records_if_balanced": int(expected_station_weeks),
        "observed_coverage_ratio": float(len(clean) / expected_station_weeks),
        "station_record_count_min": int(station_counts.min()),
        "station_record_count_median": float(station_counts.median()),
        "station_record_count_max": int(station_counts.max()),
        "precipitation": {
            "unit": config.precipitation_unit,
            "min": float(clean[config.target].min()),
            "median": float(clean[config.target].median()),
            "mean": float(clean[config.target].mean()),
            "p90": float(clean[config.target].quantile(0.90)),
            "p95": float(clean[config.target].quantile(0.95)),
            "max": float(clean[config.target].max()),
        },
        "issue_counts": {row.metric: int(row.value) for row in issues.itertuples()},
    }
    row_exclusions = (
        pd.concat(exclusion_rows, ignore_index=True)
        if exclusion_rows
        else pd.DataFrame(columns=[config.station_key, config.date_key, "reason_code"])
    )
    return AuditResult(clean, summary, issues, row_exclusions)


def data_quality_by_split(data: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    work = data.copy()
    work["split"] = assign_fixed_split(work[config.date_key], config)
    work["missing_weather_count"] = work[list(WEATHER_COLUMNS)].isna().sum(axis=1)
    gap = work.groupby(config.station_key, sort=False)[config.date_key].diff().dt.days
    work["has_weekly_gap"] = gap.notna() & gap.ne(7)
    rows: list[dict[str, Any]] = []
    for split, group in work.groupby("split", dropna=False):
        rows.append(
            {
                "split": split,
                "rows": len(group),
                "stations": group[config.station_key].nunique(),
                "target_weeks": group[config.date_key].nunique(),
                "date_min": group[config.date_key].min(),
                "date_max": group[config.date_key].max(),
                "missing_weather_values": int(group["missing_weather_count"].sum()),
                "weekly_gap_rows": int(group["has_weekly_gap"].sum()),
                "negative_precipitation": int((group[config.target] < 0).sum()),
                "precipitation_mean": float(group[config.target].mean()),
                "precipitation_p90": float(group[config.target].quantile(0.90)),
            }
        )
    return pd.DataFrame(rows)


def build_split_manifests(
    metadata: pd.DataFrame, config: ExperimentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = metadata.copy()
    manifest["target_week"] = pd.to_datetime(manifest["target_week"])
    development_start = pd.Timestamp(config.development_start)
    is_development_year = manifest["target_week"].dt.year.eq(development_start.year)
    rank_values = (
        (manifest["target_week"] - development_start).dt.days.floordiv(7).add(1)
    )
    manifest["development_week_rank"] = rank_values.where(is_development_year).astype("Int64")

    rolling_rows: list[pd.DataFrame] = []
    membership: dict[str, list[str]] = {sample_id: [] for sample_id in manifest["sample_id"]}
    for fold in config.rolling_folds:
        rank = manifest["development_week_rank"]
        role = np.select(
            [
                rank.le(fold.train_end_week).fillna(False).to_numpy(dtype=bool),
                rank.between(fold.validation_start_week, fold.validation_end_week)
                .fillna(False)
                .to_numpy(dtype=bool),
                rank.between(fold.evaluation_start_week, fold.evaluation_end_week)
                .fillna(False)
                .to_numpy(dtype=bool),
            ],
            ["train", "validation", "evaluation"],
            default="excluded",
        )
        fold_frame = manifest[
            ["sample_id", "station_code", "target_week", "development_week_rank"]
        ].copy()
        fold_frame["fold"] = fold.name
        fold_frame["fold_role"] = role
        fold_frame = fold_frame.loc[fold_frame["fold_role"] != "excluded"]
        rolling_rows.append(fold_frame)
        for row in fold_frame.itertuples(index=False):
            membership[row.sample_id].append(f"{fold.name}:{row.fold_role}")

    manifest["fold"] = manifest["sample_id"].map(lambda item: ";".join(membership[item]))
    manifest["split_version"] = config.split_version
    rolling_manifest = pd.concat(rolling_rows, ignore_index=True)
    rolling_manifest["split_version"] = config.split_version

    key_columns = ["station_code", "target_week"]
    overlap = manifest.groupby(key_columns)["split"].nunique().max()
    if overlap != 1:
        raise AssertionError("A target sample appears in more than one fixed split")
    split_week_sets = [
        set(group["target_week"])
        for _, group in manifest.groupby("split")
    ]
    for left_index, left in enumerate(split_week_sets):
        for right in split_week_sets[left_index + 1 :]:
            if left & right:
                raise AssertionError("Target-week overlap detected between fixed splits")
    return manifest, rolling_manifest
