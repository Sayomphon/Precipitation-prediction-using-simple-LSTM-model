# Weekly Precipitation Forecasting — Phase 0–4

This project modernizes the original single-series Simple LSTM approach into a weekly panel time-series foundation for one-week-ahead precipitation forecasting by `Station.Code`.

The current implementation covers only Phase 0–4 of [MODEL_UPDATE_PLAN.md](MODEL_UPDATE_PLAN.md). Phases 5–10, including neural-model experiments, are intentionally out of scope for this release.

## Why this update exists

The legacy pipeline generated sequences from the combined row order and split data by row index. That could mix stations, misalign targets, leak observed target-week weather, and overstate performance using the single available week in 2017.

The new pipeline defines a repeatable, station-safe forecasting and evaluation framework before introducing new neural architectures.

## Forecast contract

```text
X(station, t) = historical data for one station through forecast_origin
y(station, t) = Data.Precipitation for target_week
target_week   = forecast_origin + 7 days
```

Each prediction record is designed to include:

- `station_code`
- `forecast_origin`
- `target_week`
- `forecast_horizon_weeks` (`1`)
- `y_pred`
- `model_version`
- `feature_version`

## Data units and limitations

The source is the [CORGIS Weather dataset](https://corgis-edu.github.io/corgis/csv/weather/):

- Precipitation: inches
- Temperature: degrees Fahrenheit
- Wind speed: miles per hour

The supplied data contains 318 stations, 52 weeks in 2016, and one out-of-time week in 2017. The `2017-01-01` partition is a one-week sanity check only; it must not be reported as full-year 2017 performance or used for feature selection, threshold selection, or hyperparameter tuning.

## Implemented phases

| Phase | Delivered capability |
| --- | --- |
| 0 | Central experiment configuration, data contract, deterministic seeds, runtime/package metadata, and experiment naming. |
| 1 | Schema and data-quality audit, target-week split, rolling-origin folds, split manifests, and excluded-sample reason codes. |
| 2 | Station-safe sequence construction, weekly-gap rejection, train-only scaling and station vocabulary, tensor artifacts, and leakage/alignment tests. |
| 3 | Causal lag, rolling, expanding, weather, calendar, station-context, and quality features; feature registry, drift reporting, and FEAT-001 through FEAT-005 ablation. |
| 4 | Unified evaluator, six baseline models, regression/event/heavy-rain/slice metrics, clustered bootstrap comparison, locked final-test protocol, and model qualification gate. |

## Run locally

```bash
python -m pip install -r requirements.txt
python precipitation_prediction_using_simple_lstm.py \
  --data data.csv \
  --output artifacts/phase_0_4/BASE-001
```

You can also open `precipitation_prediction_using_simple_lstm.ipynb` in Google Colab and use **Run all**.

## Project layout

```text
weekly_precipitation/                 Reusable Phase 0–4 pipeline modules
precipitation_prediction_using_simple_lstm.py
                                      CLI entry point
precipitation_prediction_using_simple_lstm.ipynb
                                      Google Colab entry point
tests/test_phase_0_4.py               Automated data, leakage, sequence, split, and metric tests
docs/                                  Data contract, reproducibility, naming, and final-test protocol
```

## Generated artifacts

Each run writes reproducible outputs under `artifacts/phase_0_4/<EXPERIMENT_ID>/`, including:

- `data_contract.*`, `data_audit_summary.json`, and `data_quality_by_split.csv`
- `split_manifest.csv`, `rolling_fold_manifest.csv`, and `sequence_metadata.csv`
- `leakage_test_report.json`, `preprocessors.joblib`, and `tensors/*.npz`
- `feature_registry.csv`, `feature_ablation_metrics.csv`, and `feature_drift_report.csv`
- `metrics_summary.csv`, `fold_metrics.csv`, and `fixed_split_metrics.csv`
- `BASELINE_BENCHMARK_REPORT.md` and `MODEL_QUALIFICATION_CHECKLIST.md`
- Evaluation plots, prediction tables, model artifacts, and a SHA-256 artifact manifest

Generated artifacts, the source dataset, and images are intentionally excluded from the code commit.

## Tests

```bash
python -m pytest -q
```

The test suite covers causal future-mutation invariance, station and weekly-gap sequence integrity, train-only preprocessing, temporal split assignment, rolling-fold construction, metric behavior, and a smoke test against the supplied dataset.
