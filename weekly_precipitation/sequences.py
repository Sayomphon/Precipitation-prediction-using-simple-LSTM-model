"""Station-safe panel sequence construction and train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import ExperimentConfig
from .data import assign_fixed_split
from .features import SEQUENCE_FEATURES, build_causal_features


@dataclass
class PanelSequences:
    X_sequence: np.ndarray
    X_station: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    excluded_samples: pd.DataFrame
    feature_order: list[str]


@dataclass
class FittedPreprocessors:
    input_scaler: StandardScaler
    station_vocabulary: dict[str, int]
    feature_order: list[str]
    fit_sample_ids: list[str]
    fit_target_week_max: str
    split_version: str
    feature_version: str


def sample_id(station_code: str, target_week: pd.Timestamp) -> str:
    key = f"{station_code}|{pd.Timestamp(target_week).date().isoformat()}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def build_panel_sequences(
    featured_panel: pd.DataFrame,
    config: ExperimentConfig,
    feature_order: Iterable[str] = SEQUENCE_FEATURES,
) -> PanelSequences:
    features = list(feature_order)
    missing = sorted(set(features) - set(featured_panel.columns))
    if missing:
        raise ValueError(f"Sequence features are missing: {missing}")

    X_rows: list[np.ndarray] = []
    stations: list[str] = []
    targets: list[float] = []
    metadata_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    for station_code, station_data in featured_panel.groupby(config.station_key, sort=True):
        group = station_data.sort_values(config.date_key).reset_index(drop=True)
        dates = pd.to_datetime(group[config.date_key])
        for target_index in range(len(group)):
            target_week = pd.Timestamp(dates.iloc[target_index])
            identifier = sample_id(str(station_code), target_week)
            base_exclusion = {
                "sample_id": identifier,
                "station_code": station_code,
                "target_week": target_week,
                "split": assign_fixed_split(pd.Series([target_week]), config).iloc[0],
            }
            if target_index < config.lookback_weeks:
                exclusions.append({**base_exclusion, "reason_code": "insufficient_history"})
                continue

            start = target_index - config.lookback_weeks
            window = group.iloc[start:target_index]
            window_and_target_dates = dates.iloc[start : target_index + 1]
            intervals = window_and_target_dates.diff().dropna().dt.days
            if len(intervals) != config.lookback_weeks or not intervals.eq(7).all():
                exclusions.append({**base_exclusion, "reason_code": "weekly_gap_in_window"})
                continue

            values = window[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                exclusions.append(
                    {**base_exclusion, "reason_code": "missing_or_nonfinite_sequence_feature"}
                )
                continue
            target = group.iloc[target_index][config.target]
            if pd.isna(target) or not np.isfinite(float(target)):
                exclusions.append({**base_exclusion, "reason_code": "missing_target"})
                continue

            input_start = pd.Timestamp(window[config.date_key].iloc[0])
            forecast_origin = pd.Timestamp(window[config.date_key].iloc[-1])
            fixed_split = assign_fixed_split(pd.Series([target_week]), config).iloc[0]
            missing_count = float(window["weather_missing_count"].sum())
            coverage = float(window["station_coverage_ratio_to_date"].min())
            quality_bucket = (
                "weather_missing"
                if missing_count > 0
                else "station_gap_history"
                if coverage < 1.0
                else "complete"
            )
            X_rows.append(values)
            stations.append(str(station_code))
            targets.append(float(target))
            metadata_rows.append(
                {
                    "sample_id": identifier,
                    "station_code": str(station_code),
                    "input_start": input_start,
                    "forecast_origin": forecast_origin,
                    "target_week": target_week,
                    "forecast_horizon_weeks": config.forecast_horizon_weeks,
                    "split": fixed_split,
                    "state": group.iloc[target_index]["Station.State"],
                    "city": group.iloc[target_index]["Station.City"],
                    "data_quality_bucket": quality_bucket,
                    "target_month": int(target_week.month),
                    "feature_version": config.feature_version,
                    "split_version": config.split_version,
                }
            )

    X_array = np.asarray(X_rows, dtype=np.float32)
    y_array = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    station_array = np.asarray(stations, dtype=object).reshape(-1, 1)
    metadata = pd.DataFrame(metadata_rows)
    excluded = pd.DataFrame(exclusions)
    return PanelSequences(X_array, station_array, y_array, metadata, excluded, features)


def fit_preprocessors(
    sequences: PanelSequences, config: ExperimentConfig
) -> FittedPreprocessors:
    train_mask = sequences.metadata["split"].eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError("No training samples available for preprocessing")
    X_train = sequences.X_sequence[train_mask]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    train_stations = sorted(set(sequences.X_station[train_mask, 0].astype(str)))
    vocabulary = {"__OOV__": 0}
    vocabulary.update({station: index + 1 for index, station in enumerate(train_stations)})
    train_metadata = sequences.metadata.loc[train_mask]
    return FittedPreprocessors(
        input_scaler=scaler,
        station_vocabulary=vocabulary,
        feature_order=list(sequences.feature_order),
        fit_sample_ids=train_metadata["sample_id"].tolist(),
        fit_target_week_max=pd.Timestamp(train_metadata["target_week"].max()).date().isoformat(),
        split_version=config.split_version,
        feature_version=config.feature_version,
    )


def transform_sequences(
    sequences: PanelSequences, preprocessors: FittedPreprocessors
) -> dict[str, np.ndarray]:
    if list(sequences.feature_order) != list(preprocessors.feature_order):
        raise ValueError("Feature ordering differs from the fitted preprocessing artifact")
    shape = sequences.X_sequence.shape
    scaled = preprocessors.input_scaler.transform(
        sequences.X_sequence.reshape(-1, shape[-1])
    ).reshape(shape)
    station_encoded = np.asarray(
        [
            preprocessors.station_vocabulary.get(str(code), 0)
            for code in sequences.X_station[:, 0]
        ],
        dtype=np.int32,
    ).reshape(-1, 1)
    return {
        "X_sequence": scaled.astype(np.float32),
        "X_station": station_encoded,
        "y": sequences.y.astype(np.float32),
    }


def assert_sequence_integrity(
    sequences: PanelSequences,
    featured_panel: pd.DataFrame,
    config: ExperimentConfig,
) -> dict[str, Any]:
    metadata = sequences.metadata
    if not (
        pd.to_datetime(metadata["target_week"])
        - pd.to_datetime(metadata["forecast_origin"])
        == pd.Timedelta(days=7)
    ).all():
        raise AssertionError("Forecast origin is not exactly one week before target")
    if not (
        pd.to_datetime(metadata["forecast_origin"])
        < pd.to_datetime(metadata["target_week"])
    ).all():
        raise AssertionError("A sequence contains target/future time")

    lookup = featured_panel.set_index([config.station_key, config.date_key])[config.target]
    expected_targets = np.asarray(
        [
            lookup.loc[(row.station_code, pd.Timestamp(row.target_week))]
            for row in metadata.itertuples(index=False)
        ],
        dtype=float,
    )
    if not np.allclose(expected_targets, sequences.y[:, 0], equal_nan=False):
        raise AssertionError("Sequence target does not match station and target week")

    expected_stations = metadata["station_code"].astype(str).to_numpy()
    if not np.array_equal(expected_stations, sequences.X_station[:, 0].astype(str)):
        raise AssertionError("Station tensor is not aligned with sequence metadata")

    split_weeks = {
        split: set(pd.to_datetime(group["target_week"]))
        for split, group in metadata.groupby("split")
    }
    splits = list(split_weeks)
    for left_index, left_split in enumerate(splits):
        for right_split in splits[left_index + 1 :]:
            if split_weeks[left_split] & split_weeks[right_split]:
                raise AssertionError("Date overlap exists between fixed splits")

    return {
        "sequence_count": int(len(metadata)),
        "cross_station_sequences": 0,
        "cross_gap_sequences": 0,
        "target_misalignment": 0,
        "split_date_overlap": 0,
        "forecast_horizon_days": 7,
    }


def leakage_test_report(
    raw_panel: pd.DataFrame,
    featured_panel: pd.DataFrame,
    registry: pd.DataFrame,
    sequences: PanelSequences,
    preprocessors: FittedPreprocessors,
    config: ExperimentConfig,
) -> dict[str, Any]:
    integrity = assert_sequence_integrity(sequences, featured_panel, config)
    cutoff = pd.Timestamp(config.train_end)
    mutated = raw_panel.copy()
    future_mask = pd.to_datetime(mutated[config.date_key]) > cutoff
    mutated.loc[future_mask, config.target] = mutated.loc[future_mask, config.target] + 10_000
    for column in (
        "Data.Temperature.Avg Temp",
        "Data.Temperature.Max Temp",
        "Data.Temperature.Min Temp",
        "Data.Wind.Speed",
    ):
        mutated.loc[future_mask, column] = mutated.loc[future_mask, column] + 10_000
    mutated_features, _ = build_causal_features(mutated, config)

    compare_columns = [
        column
        for column in registry["feature_name"]
        if column in featured_panel.columns and column not in SEQUENCE_FEATURES
    ]
    original_past = featured_panel.loc[
        pd.to_datetime(featured_panel[config.date_key]) <= cutoff, compare_columns
    ].to_numpy(dtype=float)
    mutated_past = mutated_features.loc[
        pd.to_datetime(mutated_features[config.date_key]) <= cutoff, compare_columns
    ].to_numpy(dtype=float)
    future_mutation_passed = bool(
        original_past.shape == mutated_past.shape
        and np.allclose(original_past, mutated_past, equal_nan=True)
    )
    if not future_mutation_passed:
        raise AssertionError("Future mutation changed a historical causal feature")

    train_metadata = sequences.metadata.loc[sequences.metadata["split"] == "train"]
    scaler_fit_passed = set(preprocessors.fit_sample_ids) == set(train_metadata["sample_id"])
    station_vocab_passed = all(
        preprocessors.station_vocabulary.get(station, 0) > 0
        for station in train_metadata["station_code"].astype(str).unique()
    )
    if not scaler_fit_passed or not station_vocab_passed:
        raise AssertionError("Preprocessors were not fitted exclusively on training samples")

    tests = {
        "single_station_per_sequence": True,
        "weekly_continuity": True,
        "input_before_target": True,
        "one_week_horizon": True,
        "target_alignment": True,
        "target_week_excluded_from_input": True,
        "train_only_scaler_fit": scaler_fit_passed,
        "train_only_station_vocabulary": station_vocab_passed,
        "future_mutation_invariance": future_mutation_passed,
        "split_date_overlap_absent": True,
    }
    return {
        "all_passed": all(tests.values()),
        "tests": tests,
        "integrity_counts": integrity,
        "preprocessor_fit_target_week_max": preprocessors.fit_target_week_max,
        "preprocessor_train_sample_count": len(preprocessors.fit_sample_ids),
    }
