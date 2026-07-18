"""Unified Phase 4 evaluation harness and strong non-neural baselines."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

from .config import ExperimentConfig


BASELINE_NAMES = (
    "zero_precipitation",
    "global_train_mean",
    "station_persistence",
    "station_rolling_mean_4",
    "station_rolling_mean_8",
    "hist_gradient_boosting",
)


@dataclass
class BenchmarkResult:
    fold_metrics: pd.DataFrame
    fold_predictions: pd.DataFrame
    metrics_summary: pd.DataFrame
    fixed_split_metrics: pd.DataFrame
    fixed_split_predictions: pd.DataFrame
    bootstrap_comparison: pd.DataFrame
    slice_metrics: pd.DataFrame
    qualification: dict[str, Any]
    final_model: HistGradientBoostingRegressor
    final_model_features: list[str]
    final_train_sample_ids: list[str]


def make_modeling_table(
    featured_panel: pd.DataFrame,
    manifest: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:
    feature_rows = featured_panel.rename(
        columns={config.station_key: "station_code", config.date_key: "target_week"}
    )
    keep_manifest = [
        "sample_id",
        "station_code",
        "target_week",
        "forecast_origin",
        "input_start",
        "split",
        "development_week_rank",
        "data_quality_bucket",
        "state",
        "city",
        "feature_version",
        "split_version",
    ]
    available = [column for column in keep_manifest if column in manifest.columns]
    table = manifest[available].merge(
        feature_rows,
        on=["station_code", "target_week"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    )
    if table[config.target].isna().any():
        raise AssertionError("Modeling table contains samples without an aligned target")
    return table


def _numeric_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return (
        frame[features]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float64)
    )


def fit_hist_gradient_boosting(
    train: pd.DataFrame,
    features: list[str],
    config: ExperimentConfig,
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=0.2,
        early_stopping=False,
        random_state=config.random_seed,
    )
    model.fit(_numeric_matrix(train, features), train[config.target].to_numpy(dtype=float))
    return model


def _predict_all_baselines(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    config: ExperimentConfig,
    *,
    fitted_hgb: HistGradientBoostingRegressor | None = None,
) -> tuple[dict[str, np.ndarray], HistGradientBoostingRegressor]:
    model = fitted_hgb or fit_hist_gradient_boosting(train, features, config)
    predictions = {
        "zero_precipitation": np.zeros(len(evaluation), dtype=float),
        "global_train_mean": np.full(
            len(evaluation), float(train[config.target].mean()), dtype=float
        ),
        "station_persistence": evaluation["precip_lag_1"].to_numpy(dtype=float),
        "station_rolling_mean_4": evaluation["precip_rolling_4_mean"].to_numpy(dtype=float),
        "station_rolling_mean_8": evaluation["precip_rolling_8_mean"].to_numpy(dtype=float),
        "hist_gradient_boosting": np.clip(
            model.predict(_numeric_matrix(evaluation, features)), 0.0, None
        ),
    }
    return predictions, model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = float(np.abs(y_true).sum())
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan"),
        "wape": float(np.abs(y_true - y_pred).sum() / denominator)
        if denominator > 0
        else float("nan"),
        "wape_denominator": denominator,
        "median_ae": float(median_absolute_error(y_true, y_pred)),
    }


def event_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rain_threshold: float,
) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float) > rain_threshold
    predicted = np.asarray(y_pred, dtype=float) > rain_threshold
    dry_count = int((~actual).sum())
    false_alarms = int((predicted & ~actual).sum())
    pr_auc = (
        float(average_precision_score(actual.astype(int), np.asarray(y_pred, dtype=float)))
        if np.unique(actual).size == 2
        else float("nan")
    )
    return {
        "rain_precision": float(precision_score(actual, predicted, zero_division=0)),
        "rain_recall": float(recall_score(actual, predicted, zero_division=0)),
        "rain_f1": float(f1_score(actual, predicted, zero_division=0)),
        "rain_pr_auc_score": pr_auc,
        "false_alarm_rate_dry": float(false_alarms / dry_count)
        if dry_count
        else float("nan"),
        "brier_score": float("nan"),
        "rain_probability_available": False,
    }


def heavy_rain_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    actual = y_true >= threshold
    predicted = y_pred >= threshold
    hits = int((actual & predicted).sum())
    misses = int((actual & ~predicted).sum())
    false_alarms = int((~actual & predicted).sum())
    denominator = hits + misses + false_alarms
    return {
        "heavy_rain_threshold": float(threshold),
        "heavy_rain_precision": float(precision_score(actual, predicted, zero_division=0)),
        "heavy_rain_recall": float(recall_score(actual, predicted, zero_division=0)),
        "heavy_rain_csi": float(hits / denominator) if denominator else float("nan"),
        "heavy_rain_mae": float(mean_absolute_error(y_true[actual], y_pred[actual]))
        if actual.any()
        else float("nan"),
        "heavy_rain_rmse": float(np.sqrt(mean_squared_error(y_true[actual], y_pred[actual])))
        if actual.any()
        else float("nan"),
        "heavy_rain_missed_count": misses,
        "heavy_rain_actual_count": int(actual.sum()),
    }


def evaluate_prediction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: ExperimentConfig,
    heavy_threshold: float,
    extreme_threshold_p95: float,
) -> dict[str, Any]:
    extreme = heavy_rain_metrics(y_true, y_pred, extreme_threshold_p95)
    return {
        **regression_metrics(y_true, y_pred),
        **event_metrics(y_true, y_pred, config.rain_threshold),
        **heavy_rain_metrics(y_true, y_pred, heavy_threshold),
        "extreme_rain_threshold_p95": extreme["heavy_rain_threshold"],
        "extreme_rain_precision_p95": extreme["heavy_rain_precision"],
        "extreme_rain_recall_p95": extreme["heavy_rain_recall"],
        "extreme_rain_csi_p95": extreme["heavy_rain_csi"],
        "extreme_rain_mae_p95": extreme["heavy_rain_mae"],
        "extreme_rain_rmse_p95": extreme["heavy_rain_rmse"],
        "extreme_rain_missed_count_p95": extreme["heavy_rain_missed_count"],
        "extreme_rain_actual_count_p95": extreme["heavy_rain_actual_count"],
    }


def run_feature_ablation(
    modeling_data: pd.DataFrame,
    rolling_manifest: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, str]:
    rows: list[dict[str, Any]] = []
    for fold in sorted(rolling_manifest["fold"].unique()):
        fold_manifest = rolling_manifest.loc[rolling_manifest["fold"] == fold]
        train_ids = set(fold_manifest.loc[fold_manifest["fold_role"] == "train", "sample_id"])
        evaluation_ids = set(
            fold_manifest.loc[fold_manifest["fold_role"] == "evaluation", "sample_id"]
        )
        train = modeling_data.loc[modeling_data["sample_id"].isin(train_ids)]
        evaluation = modeling_data.loc[modeling_data["sample_id"].isin(evaluation_ids)]
        y_true = evaluation[config.target].to_numpy(dtype=float)
        for feature_version, features in feature_sets.items():
            model = fit_hist_gradient_boosting(train, features, config)
            prediction = np.clip(
                model.predict(_numeric_matrix(evaluation, features)), 0.0, None
            )
            metrics = regression_metrics(y_true, prediction)
            rows.append(
                {
                    "experiment_id": f"{feature_version}-{fold}",
                    "feature_version": feature_version,
                    "fold": fold,
                    "feature_count": len(features),
                    **metrics,
                }
            )
    result = pd.DataFrame(rows)
    selected = (
        result.groupby("feature_version")["mae"].median().sort_values().index[0]
    )
    return result, str(selected)


def _prediction_records(
    evaluation: pd.DataFrame,
    prediction_map: dict[str, np.ndarray],
    config: ExperimentConfig,
    *,
    fold: str | None = None,
    split: str | None = None,
) -> pd.DataFrame:
    common_columns = [
        column
        for column in (
            "sample_id",
            "station_code",
            "target_week",
            "state",
            "city",
            "data_quality_bucket",
        )
        if column in evaluation.columns
    ]
    rows: list[pd.DataFrame] = []
    for model_name, predictions in prediction_map.items():
        frame = evaluation[common_columns].copy()
        frame["model"] = model_name
        frame["fold"] = fold
        frame["split"] = split
        frame["y_true"] = evaluation[config.target].to_numpy(dtype=float)
        frame["y_pred"] = predictions
        frame["residual"] = frame["y_true"] - frame["y_pred"]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def paired_cluster_bootstrap(
    fold_predictions: pd.DataFrame,
    config: ExperimentConfig,
    challenger: str = "hist_gradient_boosting",
    baseline: str = "station_rolling_mean_8",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold, fold_frame in fold_predictions.groupby("fold"):
        subset = fold_frame.loc[fold_frame["model"].isin([challenger, baseline])]
        pivot = subset.pivot_table(
            index=["sample_id", "target_week", "y_true"],
            columns="model",
            values="y_pred",
            aggfunc="first",
        ).reset_index()
        weeks = pd.to_datetime(pivot["target_week"]).drop_duplicates().to_numpy()
        rng = np.random.default_rng(config.random_seed)
        deltas: list[float] = []
        for _ in range(config.bootstrap_iterations):
            sampled_weeks = rng.choice(weeks, size=len(weeks), replace=True)
            sampled_frames = [
                pivot.loc[pd.to_datetime(pivot["target_week"]) == pd.Timestamp(week)]
                for week in sampled_weeks
            ]
            sample = pd.concat(sampled_frames, ignore_index=True)
            challenger_mae = mean_absolute_error(sample["y_true"], sample[challenger])
            baseline_mae = mean_absolute_error(sample["y_true"], sample[baseline])
            deltas.append(float(challenger_mae - baseline_mae))
        delta_array = np.asarray(deltas)
        observed = float(
            mean_absolute_error(pivot["y_true"], pivot[challenger])
            - mean_absolute_error(pivot["y_true"], pivot[baseline])
        )
        rows.append(
            {
                "fold": fold,
                "challenger": challenger,
                "baseline": baseline,
                "mae_difference_challenger_minus_baseline": observed,
                "ci_2_5": float(np.quantile(delta_array, 0.025)),
                "ci_97_5": float(np.quantile(delta_array, 0.975)),
                "probability_challenger_better": float((delta_array < 0).mean()),
                "bootstrap_clusters": len(weeks),
                "bootstrap_iterations": config.bootstrap_iterations,
            }
        )
    return pd.DataFrame(rows)


def _slice_metrics(
    frame: pd.DataFrame,
    dimension: str,
    group_column: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value, group in frame.groupby(group_column, dropna=False, observed=True):
        metrics = regression_metrics(group["y_true"].to_numpy(), group["y_pred"].to_numpy())
        rows.append(
            {
                "dimension": dimension,
                "slice": str(value),
                "samples": len(group),
                **metrics,
            }
        )
    return rows


def build_slice_report(
    predictions: pd.DataFrame,
    train_targets: pd.Series,
    config: ExperimentConfig,
) -> pd.DataFrame:
    frame = predictions.loc[predictions["model"] == "hist_gradient_boosting"].copy()
    frame["target_week"] = pd.to_datetime(frame["target_week"])
    wet_train = train_targets.loc[train_targets > config.rain_threshold]
    p50 = float(wet_train.quantile(0.50))
    p90 = float(train_targets.quantile(config.heavy_rain_quantile))
    frame["month"] = frame["target_week"].dt.month
    frame["wet_dry"] = np.where(frame["y_true"] > config.rain_threshold, "wet", "dry")
    frame["intensity"] = pd.cut(
        frame["y_true"],
        bins=[-np.inf, config.rain_threshold, p50, p90, np.inf],
        labels=["dry", "light", "moderate", "heavy"],
        include_lowest=True,
    )
    rows: list[dict[str, Any]] = []
    for dimension, column in (
        ("station", "station_code"),
        ("state", "state"),
        ("month", "month"),
        ("wet_vs_dry", "wet_dry"),
        ("precipitation_intensity", "intensity"),
        ("data_quality", "data_quality_bucket"),
    ):
        if column in frame.columns:
            rows.extend(_slice_metrics(frame, dimension, column))

    station_rows = pd.DataFrame([row for row in rows if row["dimension"] == "station"])
    overall = regression_metrics(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy())
    rows.append({"dimension": "aggregation", "slice": "micro_all_samples", "samples": len(frame), **overall})
    if not station_rows.empty:
        rows.append(
            {
                "dimension": "aggregation",
                "slice": "macro_across_stations",
                "samples": int(station_rows["samples"].sum()),
                **{
                    metric: float(station_rows[metric].mean())
                    for metric in ("mae", "rmse", "r2", "wape", "wape_denominator", "median_ae")
                },
            }
        )
    return pd.DataFrame(rows)


def _qualification(
    fold_metrics: pd.DataFrame,
    leakage_tests_passed: bool,
    config: ExperimentConfig,
) -> dict[str, Any]:
    hgb = fold_metrics.loc[fold_metrics["model"] == "hist_gradient_boosting"].set_index("fold")
    baseline = fold_metrics.loc[
        fold_metrics["model"] == "station_rolling_mean_8"
    ].set_index("fold")
    common = hgb.index.intersection(baseline.index)
    degradation = (hgb.loc[common, "mae"] - baseline.loc[common, "mae"]) / baseline.loc[
        common, "mae"
    ]
    checks = {
        "median_mae_beats_rolling_mean_8": bool(hgb["mae"].median() < baseline["mae"].median()),
        "positive_r2_in_at_least_two_folds": bool((hgb["r2"] > 0).sum() >= 2),
        "no_unexplained_mae_degradation_over_tolerance": bool(
            (degradation <= config.qualification_mae_degradation_tolerance).all()
        ),
        "heavy_rain_recall_guardrail": bool(
            hgb["heavy_rain_recall"].median() >= baseline["heavy_rain_recall"].median()
        ),
        "leakage_tests_passed": bool(leakage_tests_passed),
    }
    return {
        "challenger": "hist_gradient_boosting",
        "strong_baseline": "station_rolling_mean_8",
        "mae_degradation_tolerance": config.qualification_mae_degradation_tolerance,
        "checks": checks,
        "qualified": all(checks.values()),
        "note": "Qualification is evidence, not a forced model promotion.",
    }


def run_baseline_benchmarks(
    modeling_data: pd.DataFrame,
    rolling_manifest: pd.DataFrame,
    selected_features: list[str],
    selected_feature_version: str,
    config: ExperimentConfig,
    *,
    leakage_tests_passed: bool,
) -> BenchmarkResult:
    metric_rows: list[dict[str, Any]] = []
    fold_prediction_frames: list[pd.DataFrame] = []

    for fold in sorted(rolling_manifest["fold"].unique()):
        fold_manifest = rolling_manifest.loc[rolling_manifest["fold"] == fold]
        train_ids = set(fold_manifest.loc[fold_manifest["fold_role"] == "train", "sample_id"])
        evaluation_ids = set(
            fold_manifest.loc[fold_manifest["fold_role"] == "evaluation", "sample_id"]
        )
        train = modeling_data.loc[modeling_data["sample_id"].isin(train_ids)]
        evaluation = modeling_data.loc[modeling_data["sample_id"].isin(evaluation_ids)]
        heavy_threshold = float(train[config.target].quantile(config.heavy_rain_quantile))
        extreme_threshold_p95 = float(
            train[config.target].quantile(config.heavy_rain_secondary_quantile)
        )
        predictions, _ = _predict_all_baselines(train, evaluation, selected_features, config)
        y_true = evaluation[config.target].to_numpy(dtype=float)
        for model_name, prediction in predictions.items():
            metric_rows.append(
                {
                    "experiment_id": config.experiment_id,
                    "model": model_name,
                    "fold": fold,
                    "split_version": config.split_version,
                    "feature_version": selected_feature_version,
                    "model_config": json.dumps(
                        {"features": len(selected_features), "loss": "absolute_error"}
                        if model_name == "hist_gradient_boosting"
                        else {"type": model_name}
                    ),
                    "samples": len(evaluation),
                    **evaluate_prediction(
                        y_true,
                        prediction,
                        config,
                        heavy_threshold,
                        extreme_threshold_p95,
                    ),
                }
            )
        fold_prediction_frames.append(
            _prediction_records(evaluation, predictions, config, fold=fold, split="evaluation")
        )

    fold_metrics = pd.DataFrame(metric_rows)
    fold_predictions = pd.concat(fold_prediction_frames, ignore_index=True)
    metric_columns = [
        "mae",
        "rmse",
        "r2",
        "wape",
        "median_ae",
        "rain_f1",
        "heavy_rain_recall",
        "heavy_rain_csi",
    ]
    summary_rows: list[dict[str, Any]] = []
    for model_name, group in fold_metrics.groupby("model"):
        row: dict[str, Any] = {"model": model_name, "folds": group["fold"].nunique()}
        for metric in metric_columns:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_median"] = group[metric].median()
            row[f"{metric}_std"] = group[metric].std(ddof=0)
        summary_rows.append(row)
    metrics_summary = pd.DataFrame(summary_rows).sort_values("mae_median")

    fixed_metric_rows: list[dict[str, Any]] = []
    fixed_prediction_frames: list[pd.DataFrame] = []
    fixed_train = modeling_data.loc[modeling_data["split"] == "train"]
    validation = modeling_data.loc[modeling_data["split"] == "validation"]
    validation_threshold = float(
        fixed_train[config.target].quantile(config.heavy_rain_quantile)
    )
    validation_threshold_p95 = float(
        fixed_train[config.target].quantile(config.heavy_rain_secondary_quantile)
    )
    validation_predictions, _ = _predict_all_baselines(
        fixed_train, validation, selected_features, config
    )
    for model_name, prediction in validation_predictions.items():
        fixed_metric_rows.append(
            {
                "model": model_name,
                "split": "validation",
                "fit_scope": "train",
                "samples": len(validation),
                **evaluate_prediction(
                    validation[config.target].to_numpy(),
                    prediction,
                    config,
                    validation_threshold,
                    validation_threshold_p95,
                ),
            }
        )
    fixed_prediction_frames.append(
        _prediction_records(validation, validation_predictions, config, split="validation")
    )

    locked_train = modeling_data.loc[modeling_data["split"].isin(["train", "validation"])]
    final_model = fit_hist_gradient_boosting(locked_train, selected_features, config)
    locked_threshold = float(locked_train[config.target].quantile(config.heavy_rain_quantile))
    locked_threshold_p95 = float(
        locked_train[config.target].quantile(config.heavy_rain_secondary_quantile)
    )
    for split in ("final_test", "spot_check_2017"):
        evaluation = modeling_data.loc[modeling_data["split"] == split]
        prediction_map, _ = _predict_all_baselines(
            locked_train,
            evaluation,
            selected_features,
            config,
            fitted_hgb=final_model,
        )
        for model_name, prediction in prediction_map.items():
            fixed_metric_rows.append(
                {
                    "model": model_name,
                    "split": split,
                    "fit_scope": "train_plus_validation_locked",
                    "samples": len(evaluation),
                    **evaluate_prediction(
                        evaluation[config.target].to_numpy(),
                        prediction,
                        config,
                        locked_threshold,
                        locked_threshold_p95,
                    ),
                }
            )
        fixed_prediction_frames.append(
            _prediction_records(evaluation, prediction_map, config, split=split)
        )

    fixed_metrics = pd.DataFrame(fixed_metric_rows)
    fixed_predictions = pd.concat(fixed_prediction_frames, ignore_index=True)
    bootstrap = paired_cluster_bootstrap(fold_predictions, config)
    final_predictions = fixed_predictions.loc[fixed_predictions["split"] == "final_test"]
    slices = build_slice_report(final_predictions, locked_train[config.target], config)
    qualification = _qualification(fold_metrics, leakage_tests_passed, config)

    return BenchmarkResult(
        fold_metrics=fold_metrics,
        fold_predictions=fold_predictions,
        metrics_summary=metrics_summary,
        fixed_split_metrics=fixed_metrics,
        fixed_split_predictions=fixed_predictions,
        bootstrap_comparison=bootstrap,
        slice_metrics=slices,
        qualification=qualification,
        final_model=final_model,
        final_model_features=selected_features,
        final_train_sample_ids=locked_train["sample_id"].tolist(),
    )
