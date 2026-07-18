"""Generate the compact Colab entry-point notebook from versioned cell sources."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "precipitation_prediction_using_simple_lstm.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# Weekly Precipitation Forecasting — Phase 0–4

Notebook นี้เป็น Google Colab entry point ของ panel time-series pipeline และตั้งใจรันเฉพาะ Phase 0–4: contract/reproducibility, audit/split, panel sequences, causal features และ baseline evaluation

Forecast: `Station.Code` รายสัปดาห์ล่วงหน้า 1 สัปดาห์; precipitation unit = **inch**. ปี 2017 เป็น one-week spot check เท่านั้น"""
    ),
    markdown("## 0. Install and import"),
    code(
        """%pip install -q -r requirements.txt

from dataclasses import replace
from pathlib import Path
import json
import pandas as pd

from weekly_precipitation import ExperimentConfig, run_phase_0_4"""
    ),
    markdown("## Phase 0 — Central config and reproducibility"),
    code(
        """CONFIG = replace(
    ExperimentConfig(),
    experiment_id="BASE-001",
    forecast_horizon_weeks=1,
    lookback_weeks=8,
    random_seed=42,
    rain_threshold=0.0,
    heavy_rain_quantile=0.90,
)
OUTPUT_DIR = Path("artifacts/phase_0_4") / CONFIG.experiment_id
CONFIG.to_dict()"""
    ),
    markdown(
        """Experiment naming: `BASE-NNN`, `GRU-NNN`, `LSTM-EMB-NNN`, `TCN-NNN`. ทุก metric report ผูกกับ experiment ID, split version, feature version, model config และ runtime metadata"""
    ),
    markdown("## Run Phase 0–4 end to end"),
    code(
        """summary = run_phase_0_4(
    data_path="data.csv",
    output_dir=OUTPUT_DIR,
    config=CONFIG,
)
summary"""
    ),
    markdown("## Phase 0–1 — Contract, audit and split manifest"),
    code(
        """display(pd.read_csv(OUTPUT_DIR / "data_contract.csv"))
display(pd.read_csv(OUTPUT_DIR / "data_quality_by_split.csv"))
display(pd.read_csv(OUTPUT_DIR / "split_manifest.csv").groupby("split").agg(samples=("sample_id", "size"), stations=("station_code", "nunique"), target_weeks=("target_week", "nunique")))"""
    ),
    markdown("## Phase 2 — Sequence alignment and leakage gates"),
    code(
        """display(pd.read_csv(OUTPUT_DIR / "sequence_metadata.csv").head())
display(pd.read_csv(OUTPUT_DIR / "excluded_samples.csv")["reason_code"].value_counts())
print(json.loads((OUTPUT_DIR / "leakage_test_report.json").read_text()))"""
    ),
    markdown("![Panel sequence examples](artifacts/phase_0_4/BASE-001/sequence_examples.png)"),
    markdown("## Phase 3 — Feature registry, ablation and drift"),
    code(
        """registry = pd.read_csv(OUTPUT_DIR / "feature_registry.csv")
display(registry.groupby(["feature_group", "leakage_risk"]).size().rename("features"))
display(pd.read_csv(OUTPUT_DIR / "feature_ablation_metrics.csv").groupby("feature_version").agg(median_mae=("mae", "median"), mean_mae=("mae", "mean")).sort_values("median_mae"))
display(pd.read_csv(OUTPUT_DIR / "feature_drift_report.csv").sort_values("psi", ascending=False).head(20))"""
    ),
    markdown("## Phase 4 — Unified baselines and qualification"),
    code(
        """display(pd.read_csv(OUTPUT_DIR / "metrics_summary.csv").sort_values("mae_median"))
display(pd.read_csv(OUTPUT_DIR / "fixed_split_metrics.csv").query("split == 'final_test'").sort_values("mae"))
print(json.loads((OUTPUT_DIR / "model_qualification.json").read_text()))"""
    ),
    markdown(
        """## Interpretation guardrails

- MAE เป็น primary metric; ต้องดู RMSE, R², WAPE denominator, event/heavy-rain และ station macro/micro ร่วมกัน
- Feature/model selection ใช้ development folds เท่านั้น
- Final test ถูก lock และ 2017 มีเพียงสัปดาห์เดียว
- Phase 5–10 ไม่ถูกรันใน notebook นี้"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(OUTPUT)
