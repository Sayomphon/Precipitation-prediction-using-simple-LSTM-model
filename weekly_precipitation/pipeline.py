"""End-to-end implementation of MODEL_UPDATE_PLAN Phase 0 through Phase 4."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .config import ExperimentConfig, data_contract, default_output_dir
from .data import (
    build_split_manifests,
    data_quality_by_split,
    load_and_audit,
)
from .evaluation import (
    BenchmarkResult,
    fit_hist_gradient_boosting,
    make_modeling_table,
    run_baseline_benchmarks,
    run_feature_ablation,
)
from .features import (
    SEQUENCE_FEATURES,
    ablation_feature_sets,
    build_causal_features,
    feature_drift_report,
)
from .reproducibility import runtime_metadata, set_global_determinism, write_json
from .sequences import (
    build_panel_sequences,
    fit_preprocessors,
    leakage_test_report,
    transform_sequences,
)


DATA_SOURCE_URL = "https://corgis-edu.github.io/corgis/csv/weather/"


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str], decimals: int = 4) -> str:
    subset = frame.loc[:, [column for column in columns if column in frame.columns]].copy()
    if subset.empty:
        return "_No rows._"
    for column in subset.select_dtypes(include=["number"]).columns:
        subset[column] = subset[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.{decimals}f}"
        )
    headers = [str(column) for column in subset.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in subset.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def _feature_distribution_summary(
    modeling_data: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split, group in modeling_data.groupby("split"):
        for feature in feature_columns:
            values = pd.to_numeric(group[feature], errors="coerce")
            rows.append(
                {
                    "split": split,
                    "feature_name": feature,
                    "count": values.notna().sum(),
                    "missing_rate": values.isna().mean(),
                    "mean": values.mean(),
                    "std": values.std(),
                    "p10": values.quantile(0.10),
                    "median": values.median(),
                    "p90": values.quantile(0.90),
                }
            )
    return pd.DataFrame(rows)


def _save_split_tensors(
    output_dir: Path,
    metadata: pd.DataFrame,
    tensors: dict[str, np.ndarray],
) -> None:
    tensor_dir = output_dir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "final_test", "spot_check_2017"):
        mask = metadata["split"].eq(split).to_numpy()
        np.savez_compressed(
            tensor_dir / f"{split}.npz",
            X_sequence=tensors["X_sequence"][mask],
            X_station=tensors["X_station"][mask],
            y=tensors["y"][mask],
            sample_id=metadata.loc[mask, "sample_id"].to_numpy(dtype=str),
        )


def _plot_sequence_examples(
    output_dir: Path,
    sequences: Any,
    config: ExperimentConfig,
) -> None:
    candidates = sequences.metadata.loc[sequences.metadata["split"] == "validation"].head(4)
    feature_index = sequences.feature_order.index("observed_precipitation")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (position, row) in zip(axes.ravel(), candidates.iterrows()):
        sequence_values = sequences.X_sequence[position, :, feature_index]
        dates = pd.date_range(
            pd.Timestamp(row["input_start"]),
            pd.Timestamp(row["forecast_origin"]),
            periods=config.lookback_weeks,
        )
        axis.plot(dates, sequence_values, marker="o", label="Historical input")
        axis.scatter(
            [pd.Timestamp(row["target_week"])],
            [float(sequences.y[position, 0])],
            marker="X",
            s=80,
            color="tab:red",
            label="Target",
        )
        axis.set_title(f"{row['station_code']} → {pd.Timestamp(row['target_week']).date()}")
        axis.set_ylabel(f"Precipitation ({config.precipitation_unit})")
        axis.tick_params(axis="x", rotation=30)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Panel sequence alignment examples")
    figure.savefig(output_dir / "sequence_examples.png", dpi=150)
    plt.close(figure)


def _evaluation_artifacts(
    output_dir: Path,
    benchmark: BenchmarkResult,
    modeling_data: pd.DataFrame,
    config: ExperimentConfig,
) -> None:
    final_predictions = benchmark.fixed_split_predictions.loc[
        (benchmark.fixed_split_predictions["split"] == "final_test")
        & (benchmark.fixed_split_predictions["model"] == "hist_gradient_boosting")
    ].copy()
    locked_train = modeling_data.loc[modeling_data["sample_id"].isin(benchmark.final_train_sample_ids)]
    heavy_threshold = float(locked_train[config.target].quantile(config.heavy_rain_quantile))

    station_errors = (
        final_predictions.assign(abs_error=lambda frame: frame["residual"].abs())
        .groupby("station_code")
        .agg(samples=("sample_id", "size"), mae=("abs_error", "mean"), max_error=("abs_error", "max"))
        .sort_values("mae", ascending=False)
        .reset_index()
    )
    week_errors = (
        final_predictions.assign(abs_error=lambda frame: frame["residual"].abs())
        .groupby("target_week")
        .agg(samples=("sample_id", "size"), mae=("abs_error", "mean"), max_error=("abs_error", "max"))
        .sort_values("mae", ascending=False)
        .reset_index()
    )
    station_errors.to_csv(output_dir / "worst_stations.csv", index=False)
    week_errors.to_csv(output_dir / "worst_target_weeks.csv", index=False)

    heavy_events = final_predictions.loc[final_predictions["y_true"] >= heavy_threshold].copy()
    heavy_events["heavy_threshold"] = heavy_threshold
    heavy_events["missed_event"] = heavy_events["y_pred"] < heavy_threshold
    heavy_events.sort_values(["missed_event", "y_true"], ascending=[False, False]).to_csv(
        output_dir / "heavy_rain_events.csv", index=False
    )

    actual_rain = final_predictions["y_true"].gt(config.rain_threshold).astype(int)
    predicted_rain = final_predictions["y_pred"].gt(config.rain_threshold).astype(int)
    matrix = confusion_matrix(actual_rain, predicted_rain, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_dry", "actual_rain"], columns=["pred_dry", "pred_rain"]).to_csv(
        output_dir / "rain_confusion_matrix.csv"
    )

    example_stations = (
        final_predictions.groupby("station_code").size().sort_values(ascending=False).head(4).index
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, station_code in zip(axes.ravel(), example_stations):
        group = final_predictions.loc[final_predictions["station_code"] == station_code].sort_values(
            "target_week"
        )
        axis.plot(group["target_week"], group["y_true"], marker="o", label="True")
        axis.plot(group["target_week"], group["y_pred"], marker="o", label="Predicted")
        axis.set_title(str(station_code))
        axis.tick_params(axis="x", rotation=30)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Locked final-test: true vs predicted")
    figure.savefig(output_dir / "true_vs_predicted_examples.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(final_predictions["residual"], bins=40, color="tab:blue", alpha=0.8)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_title("Final-test residual distribution")
    axis.set_xlabel("y_true - y_pred")
    axis.set_ylabel("Samples")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "residual_distribution.png", dpi=150)
    plt.close(figure)

    p50 = float(locked_train.loc[locked_train[config.target] > 0, config.target].quantile(0.5))
    final_predictions["intensity"] = pd.cut(
        final_predictions["y_true"],
        bins=[-np.inf, config.rain_threshold, p50, heavy_threshold, np.inf],
        labels=["dry", "light", "moderate", "heavy"],
    )
    grouped_errors = [
        group["residual"].abs().to_numpy()
        for _, group in final_predictions.groupby("intensity", observed=True)
    ]
    labels = [
        str(value)
        for value, _ in final_predictions.groupby("intensity", observed=True)
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot(grouped_errors, tick_labels=labels, showfliers=False)
    axis.set_title("Absolute error by precipitation intensity")
    axis.set_ylabel(f"Absolute error ({config.precipitation_unit})")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "error_by_precipitation_intensity.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    axis.set_xticks([0, 1], labels=["Dry", "Rain"])
    axis.set_yticks([0, 1], labels=["Dry", "Rain"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Final-test rain confusion matrix")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "rain_confusion_matrix.png", dpi=150)
    plt.close(figure)


def _reproducibility_prediction_check(
    modeling_data: pd.DataFrame,
    features: list[str],
    config: ExperimentConfig,
) -> dict[str, Any]:
    train = modeling_data.loc[modeling_data["split"] == "train"]
    validation = modeling_data.loc[modeling_data["split"] == "validation"]
    first = fit_hist_gradient_boosting(train, features, config)
    second = fit_hist_gradient_boosting(train, features, config)
    X = validation[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    matrix = X.to_numpy(dtype=float)
    difference = np.abs(first.predict(matrix) - second.predict(matrix))
    maximum = float(difference.max()) if len(difference) else 0.0
    return {
        "model": "hist_gradient_boosting",
        "seed": config.random_seed,
        "maximum_absolute_prediction_difference": maximum,
        "tolerance": config.reproducibility_tolerance,
        "passed": maximum <= config.reproducibility_tolerance,
    }


def _write_reports(
    output_dir: Path,
    config: ExperimentConfig,
    audit_summary: dict[str, Any],
    sequence_metadata: pd.DataFrame,
    exclusions: pd.DataFrame,
    ablation: pd.DataFrame,
    selected_feature_version: str,
    benchmark: BenchmarkResult,
    reproducibility_check: dict[str, Any],
) -> None:
    audit_report = f"""# Data Audit Summary

- Valid rows: {audit_summary['rows_valid']:,} / {audit_summary['rows_raw']:,}
- Stations: {audit_summary['stations']}
- Target weeks: {audit_summary['unique_weeks']}
- Date range: {audit_summary['date_min']} to {audit_summary['date_max']}
- Balanced-panel coverage: {audit_summary['observed_coverage_ratio']:.4%}
- Precipitation unit: `{config.precipitation_unit}` (documented by the CORGIS source)
- Valid panel sequences: {len(sequence_metadata):,}
- Excluded candidate samples: {len(exclusions):,}

The 2017 partition is a one-week out-of-time spot check, not a full-year test.
"""
    (output_dir / "DATA_AUDIT_SUMMARY.md").write_text(audit_report, encoding="utf-8")

    selected_rows = ablation.loc[ablation["feature_version"] == selected_feature_version]
    rolling_baseline = benchmark.fold_metrics.loc[
        benchmark.fold_metrics["model"] == "station_rolling_mean_8", ["fold", "mae"]
    ].rename(columns={"mae": "rolling_8_mae"})
    win_frame = selected_rows.merge(rolling_baseline, on="fold")
    wins = int((win_frame["mae"] < win_frame["rolling_8_mae"]).sum())
    ablation_report = f"""# Feature Ablation Report

Selected feature set: **{selected_feature_version}**, chosen by median evaluation MAE across rolling folds.

{_markdown_table(ablation.groupby('feature_version', as_index=False).agg(median_mae=('mae', 'median'), mean_mae=('mae', 'mean'), folds=('fold', 'nunique')).sort_values('median_mae'), ['feature_version', 'median_mae', 'mean_mae', 'folds'])}

The selected set beats the station rolling-8 baseline in **{wins}/3** rolling folds. Selection uses development folds only; final-test and 2017 labels are not used.
"""
    (output_dir / "FEATURE_ABLATION_REPORT.md").write_text(ablation_report, encoding="utf-8")

    summary_columns = [
        "model",
        "mae_median",
        "mae_std",
        "rmse_median",
        "r2_median",
        "wape_median",
        "heavy_rain_recall_median",
    ]
    final_metrics = benchmark.fixed_split_metrics.loc[
        benchmark.fixed_split_metrics["split"] == "final_test"
    ].sort_values("mae")
    benchmark_report = f"""# Phase 4 Baseline Benchmark

Experiment `{config.experiment_id}` uses split `{config.split_version}` and selected feature set `{selected_feature_version}`. MAE is the primary metric. Precipitation is measured in `{config.precipitation_unit}`.

## Rolling-origin summary

{_markdown_table(benchmark.metrics_summary, summary_columns)}

## Locked final test (2016-11-06 to 2016-12-25)

{_markdown_table(final_metrics, ['model', 'samples', 'mae', 'rmse', 'r2', 'wape', 'wape_denominator', 'median_ae', 'rain_precision', 'rain_recall', 'rain_f1', 'heavy_rain_recall', 'heavy_rain_csi', 'extreme_rain_recall_p95'])}

## Qualification

- Qualified: **{benchmark.qualification['qualified']}**
- Checks: `{json.dumps(benchmark.qualification['checks'], ensure_ascii=False)}`
- Reproducibility rerun passed: **{reproducibility_check['passed']}** (max prediction difference {reproducibility_check['maximum_absolute_prediction_difference']:.3g})

The 2017 result is explicitly a one-week spot check and must not be interpreted as annual generalization. P90 and P95 event thresholds are fitted from each training partition only. Brier score/calibration and epoch training curves are not applicable because these regression baselines do not emit calibrated rain probabilities and are not epoch-trained neural networks.
"""
    (output_dir / "BASELINE_BENCHMARK_REPORT.md").write_text(benchmark_report, encoding="utf-8")

    qualification_lines = [
        f"- [{'x' if passed else ' '}] {name}"
        for name, passed in benchmark.qualification["checks"].items()
    ]
    qualification_report = "# Model Qualification Checklist\n\n" + "\n".join(qualification_lines)
    qualification_report += f"\n\nOverall qualified: **{benchmark.qualification['qualified']}**\n"
    (output_dir / "MODEL_QUALIFICATION_CHECKLIST.md").write_text(
        qualification_report, encoding="utf-8"
    )

    final_protocol = f"""# Locked Final-Test Protocol

1. Select feature groups and tune models only with rolling folds and the fixed validation split.
2. Freeze `{selected_feature_version}`, model configuration, rain threshold policy, and metric code.
3. Fit the locked baseline on train + validation only (target weeks through `{config.validation_end}`).
4. Evaluate once on `{config.final_test_start}` through `{config.final_test_end}`.
5. Evaluate the same locked model on `{config.spot_check_date}` as a one-week out-of-time sanity check.
6. Never use final-test or spot-check results to revise features, thresholds, or hyperparameters.
"""
    (output_dir / "LOCKED_FINAL_TEST_PROTOCOL.md").write_text(final_protocol, encoding="utf-8")


def _artifact_manifest(output_dir: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(
                {
                    "path": str(path.relative_to(output_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                }
            )
    return {"artifact_count": len(files), "artifacts": files}


def run_phase_0_4(
    data_path: str | Path = "data.csv",
    output_dir: str | Path | None = None,
    config: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Execute only MODEL_UPDATE_PLAN Phase 0, 1, 2, 3 and 4."""

    config = config or ExperimentConfig()
    config.validate()
    output = Path(output_dir) if output_dir is not None else default_output_dir(config)
    output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    determinism = set_global_determinism(config.random_seed)
    timings: list[dict[str, Any]] = []

    def timed(stage: str, function: Any) -> Any:
        stage_start = time.perf_counter()
        value = function()
        timings.append({"stage": stage, "duration_seconds": time.perf_counter() - stage_start})
        return value

    write_json(output / "experiment_config.json", config.to_dict())
    contract_frame = pd.DataFrame(data_contract(config))
    contract_frame.to_csv(output / "data_contract.csv", index=False)
    write_json(
        output / "data_contract.json",
        {
            "source": DATA_SOURCE_URL,
            "forecast_contract": {
                "station_code": "forecast entity",
                "forecast_origin": "latest observed weekly input",
                "target_week": "forecast_origin + 7 days",
                "forecast_horizon_weeks": 1,
                "y_pred_unit": config.precipitation_unit,
                "model_version": "required on prediction output",
                "feature_version": config.feature_version,
            },
            "fields": _records(contract_frame),
        },
    )

    audit = timed("phase_1_data_audit", lambda: load_and_audit(str(data_path), config))
    write_json(output / "data_audit_summary.json", audit.summary)
    audit.issues.to_csv(output / "data_quality_issues.csv", index=False)
    quality_by_split = data_quality_by_split(audit.data, config)
    quality_by_split.to_csv(output / "data_quality_by_split.csv", index=False)

    featured_panel, registry = timed(
        "phase_3_causal_features", lambda: build_causal_features(audit.data, config)
    )
    registry.to_csv(output / "feature_registry.csv", index=False)
    write_json(output / "feature_registry.json", _records(registry))

    sequences = timed(
        "phase_2_panel_sequences", lambda: build_panel_sequences(featured_panel, config)
    )
    manifest, rolling_manifest = build_split_manifests(sequences.metadata, config)
    manifest.to_csv(output / "split_manifest.csv", index=False)
    rolling_manifest.to_csv(output / "rolling_fold_manifest.csv", index=False)
    sequences.metadata.to_csv(output / "sequence_metadata.csv", index=False)
    excluded = sequences.excluded_samples.copy()
    if not audit.row_exclusions.empty:
        raw_excluded = audit.row_exclusions.rename(
            columns={config.station_key: "station_code", config.date_key: "target_week"}
        )
        raw_excluded["sample_id"] = ""
        raw_excluded["split"] = "raw_validation"
        excluded = pd.concat(
            [excluded, raw_excluded[excluded.columns]], ignore_index=True
        )
    excluded.to_csv(output / "excluded_samples.csv", index=False)
    (
        manifest.groupby(["station_code", "split"], as_index=False)
        .agg(samples=("sample_id", "size"), target_weeks=("target_week", "nunique"))
        .to_csv(output / "sample_counts_by_station_split.csv", index=False)
    )

    preprocessors = fit_preprocessors(sequences, config)
    tensors = transform_sequences(sequences, preprocessors)
    joblib.dump(preprocessors, output / "preprocessors.joblib")
    write_json(
        output / "preprocessor_metadata.json",
        {
            "feature_order": preprocessors.feature_order,
            "station_vocabulary": preprocessors.station_vocabulary,
            "oov_index": 0,
            "fit_sample_count": len(preprocessors.fit_sample_ids),
            "fit_target_week_max": preprocessors.fit_target_week_max,
            "fit_scope": "fixed train split only",
        },
    )
    _save_split_tensors(output, sequences.metadata, tensors)
    leakage = timed(
        "phase_2_leakage_tests",
        lambda: leakage_test_report(
            audit.data, featured_panel, registry, sequences, preprocessors, config
        ),
    )
    write_json(output / "leakage_test_report.json", leakage)
    _plot_sequence_examples(output, sequences, config)

    modeling_data = make_modeling_table(featured_panel, manifest, config)
    feature_sets = ablation_feature_sets(registry)
    all_tabular_features = feature_sets["FEAT-005"]
    distributions = _feature_distribution_summary(modeling_data, all_tabular_features)
    distributions.to_csv(output / "feature_distribution_summary.csv", index=False)
    drift = feature_drift_report(modeling_data, all_tabular_features)
    drift.to_csv(output / "feature_drift_report.csv", index=False)

    ablation, selected_feature_version = timed(
        "phase_3_feature_ablation",
        lambda: run_feature_ablation(modeling_data, rolling_manifest, feature_sets, config),
    )
    ablation.to_csv(output / "feature_ablation_metrics.csv", index=False)
    selected_features = feature_sets[selected_feature_version]
    write_json(
        output / "selected_feature_set.json",
        {
            "selected_feature_version": selected_feature_version,
            "selection_metric": "median rolling-fold MAE",
            "features": selected_features,
            "selection_scope": "rolling development folds only",
        },
    )

    benchmark = timed(
        "phase_4_baselines",
        lambda: run_baseline_benchmarks(
            modeling_data,
            rolling_manifest,
            selected_features,
            selected_feature_version,
            config,
            leakage_tests_passed=bool(leakage["all_passed"]),
        ),
    )
    benchmark.fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    benchmark.fold_predictions.to_csv(output / "fold_predictions.csv", index=False)
    benchmark.metrics_summary.to_csv(output / "metrics_summary.csv", index=False)
    benchmark.fixed_split_metrics.to_csv(output / "fixed_split_metrics.csv", index=False)
    benchmark.fixed_split_predictions.to_csv(output / "fixed_split_predictions.csv", index=False)
    benchmark.bootstrap_comparison.to_csv(output / "bootstrap_mae_comparison.csv", index=False)
    benchmark.slice_metrics.to_csv(output / "slice_metrics.csv", index=False)
    write_json(output / "model_qualification.json", benchmark.qualification)
    joblib.dump(
        {
            "model": benchmark.final_model,
            "features": benchmark.final_model_features,
            "fit_sample_ids": benchmark.final_train_sample_ids,
            "feature_version": selected_feature_version,
            "split_version": config.split_version,
        },
        output / "locked_hist_gradient_boosting.joblib",
    )

    reproducibility_check = timed(
        "phase_0_reproducibility_check",
        lambda: _reproducibility_prediction_check(modeling_data, selected_features, config),
    )
    if not reproducibility_check["passed"]:
        raise AssertionError("Same-seed baseline rerun exceeded reproducibility tolerance")
    write_json(output / "reproducibility_check.json", reproducibility_check)
    _evaluation_artifacts(output, benchmark, modeling_data, config)
    _write_reports(
        output,
        config,
        audit.summary,
        sequences.metadata,
        excluded,
        ablation,
        selected_feature_version,
        benchmark,
        reproducibility_check,
    )

    pd.DataFrame(timings).to_csv(output / "runtime_report.csv", index=False)
    completed_at = datetime.now(timezone.utc)
    metadata = runtime_metadata(
        determinism, started_at=started_at, completed_at=completed_at
    )
    metadata.update(
        {
            "experiment_id": config.experiment_id,
            "pipeline_version": config.pipeline_version,
            "feature_registry_version": config.feature_version,
            "selected_feature_version": selected_feature_version,
            "split_version": config.split_version,
            "sequence_samples": len(sequences.metadata),
            "model_config": {
                "model": "HistGradientBoostingRegressor",
                "loss": "absolute_error",
                "selected_feature_count": len(selected_features),
            },
        }
    )
    write_json(output / "run_metadata.json", metadata)

    summary = {
        "experiment_id": config.experiment_id,
        "output_dir": str(output.resolve()),
        "phases_completed": [0, 1, 2, 3, 4],
        "rows_valid": audit.summary["rows_valid"],
        "stations": audit.summary["stations"],
        "sequence_samples": len(sequences.metadata),
        "selected_feature_version": selected_feature_version,
        "leakage_tests_passed": leakage["all_passed"],
        "qualification_passed": benchmark.qualification["qualified"],
        "reproducibility_check_passed": reproducibility_check["passed"],
    }
    write_json(output / "run_summary.json", summary)
    write_json(output / "artifact_manifest.json", _artifact_manifest(output))
    return summary
