from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from weekly_precipitation.config import ExperimentConfig, data_contract
from weekly_precipitation.data import (
    assign_fixed_split,
    build_split_manifests,
    load_and_audit,
)
from weekly_precipitation.evaluation import event_metrics, regression_metrics
from weekly_precipitation.features import SEQUENCE_FEATURES, build_causal_features
from weekly_precipitation.sequences import (
    assert_sequence_integrity,
    build_panel_sequences,
    fit_preprocessors,
    transform_sequences,
)


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_panel(weeks: int = 20) -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2016-01-03", periods=weeks, freq="7D")
    for station_index, station in enumerate(("AAA", "BBB")):
        for week_index, date in enumerate(dates):
            rows.append(
                {
                    "Data.Precipitation": float((week_index + station_index) % 5) / 10,
                    "Date.Full": date,
                    "Date.Month": date.month,
                    "Date.Week of": date.day,
                    "Date.Year": date.year,
                    "Station.City": f"City {station}",
                    "Station.Code": station,
                    "Station.Location": f"City {station}, TS",
                    "Station.State": "Test State",
                    "Data.Temperature.Avg Temp": 60 + week_index,
                    "Data.Temperature.Max Temp": 65 + week_index,
                    "Data.Temperature.Min Temp": 55 + week_index,
                    "Data.Wind.Direction": week_index % 36,
                    "Data.Wind.Speed": 5.0 + station_index,
                }
            )
    return pd.DataFrame(rows)


def test_data_contract_has_documented_target_unit() -> None:
    config = ExperimentConfig()
    contract = {row["field"]: row for row in data_contract(config)}
    assert contract[config.target]["unit_or_semantics"] == "inch"
    assert config.forecast_horizon_weeks == 1


def test_fixed_split_uses_target_week_boundaries() -> None:
    config = ExperimentConfig()
    dates = pd.Series(
        pd.to_datetime(["2016-09-04", "2016-09-11", "2016-11-06", "2017-01-01"])
    )
    assert assign_fixed_split(dates, config).tolist() == [
        "train",
        "validation",
        "final_test",
        "spot_check_2017",
    ]


def test_future_mutation_does_not_change_historical_causal_features() -> None:
    config = replace(ExperimentConfig(), lookback_weeks=4)
    panel = _synthetic_panel()
    original, registry = build_causal_features(panel, config)
    cutoff = pd.Timestamp("2016-03-20")
    mutated = panel.copy()
    future = mutated["Date.Full"] > cutoff
    mutated.loc[future, "Data.Precipitation"] += 999
    mutated.loc[future, "Data.Temperature.Avg Temp"] += 999
    changed, _ = build_causal_features(mutated, config)
    causal_columns = [
        column
        for column in registry["feature_name"]
        if column in original and column not in SEQUENCE_FEATURES
    ]
    past = original["Date.Full"] <= cutoff
    assert np.allclose(
        original.loc[past, causal_columns].to_numpy(dtype=float),
        changed.loc[past, causal_columns].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_sequences_never_cross_station_or_weekly_gap() -> None:
    config = replace(ExperimentConfig(), lookback_weeks=4)
    panel = _synthetic_panel()
    panel = panel.loc[
        ~((panel["Station.Code"] == "BBB") & (panel["Date.Full"] == pd.Timestamp("2016-02-14")))
    ]
    featured, _ = build_causal_features(panel, config)
    sequences = build_panel_sequences(featured, config)
    report = assert_sequence_integrity(sequences, featured, config)
    assert report["cross_station_sequences"] == 0
    assert report["cross_gap_sequences"] == 0
    assert "weekly_gap_in_window" in set(sequences.excluded_samples["reason_code"])
    assert np.all(
        pd.to_datetime(sequences.metadata["target_week"])
        - pd.to_datetime(sequences.metadata["forecast_origin"])
        == pd.Timedelta(days=7)
    )


def test_preprocessor_is_fitted_on_train_samples_only() -> None:
    config = replace(ExperimentConfig(), lookback_weeks=4)
    featured, _ = build_causal_features(_synthetic_panel(), config)
    sequences = build_panel_sequences(featured, config)
    preprocessors = fit_preprocessors(sequences, config)
    transformed = transform_sequences(sequences, preprocessors)
    train_ids = set(
        sequences.metadata.loc[sequences.metadata["split"] == "train", "sample_id"]
    )
    assert set(preprocessors.fit_sample_ids) == train_ids
    assert preprocessors.station_vocabulary["__OOV__"] == 0
    assert transformed["X_sequence"].shape == sequences.X_sequence.shape


def test_rolling_manifest_matches_calendar_week_rank() -> None:
    config = replace(ExperimentConfig(), lookback_weeks=4)
    featured, _ = build_causal_features(_synthetic_panel(), config)
    sequences = build_panel_sequences(featured, config)
    manifest, rolling = build_split_manifests(sequences.metadata, config)
    assert manifest["development_week_rank"].min() == 5
    fold_one = rolling.loc[rolling["fold"] == "fold_1"]
    assert fold_one.loc[fold_one["fold_role"] == "train", "development_week_rank"].max() <= 28


def test_unified_metrics_are_well_defined() -> None:
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([0.0, 1.5, 1.0])
    regression = regression_metrics(y_true, y_pred)
    event = event_metrics(y_true, y_pred, 0.0)
    assert np.isclose(regression["mae"], 0.5)
    assert regression["wape_denominator"] == 3.0
    assert event["rain_precision"] == 1.0
    assert event["rain_recall"] == 1.0


def test_real_dataset_phase_1_and_2_smoke() -> None:
    config = ExperimentConfig()
    audit = load_and_audit(str(ROOT / "data.csv"), config)
    featured, _ = build_causal_features(audit.data, config)
    sequences = build_panel_sequences(featured, config)
    report = assert_sequence_integrity(sequences, featured, config)
    assert audit.summary["stations"] == 318
    assert audit.summary["unique_weeks"] == 53
    assert len(sequences.metadata) > 14_000
    assert report["target_misalignment"] == 0
