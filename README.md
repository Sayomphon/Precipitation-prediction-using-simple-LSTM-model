# Weekly Precipitation Forecasting — Phase 0–4

โปรเจกต์นี้เปลี่ยนจาก Simple LSTM แบบ single series เดิมเป็น weekly panel time-series foundation สำหรับพยากรณ์ปริมาณฝนล่วงหน้า 1 สัปดาห์แยกตาม `Station.Code` โดย implementation ปัจจุบันครอบคลุมเฉพาะ Phase 0–4 ของ `MODEL_UPDATE_PLAN.md` เท่านั้น

Pipeline ใหม่แก้ปัญหาหลักของโค้ดเดิม ได้แก่ sequence ข้ามสถานี, row-index split, target misalignment, observed target-week weather leakage และการประเมินจากปี 2017 ที่มีข้อมูลเพียงสัปดาห์เดียว

## Forecast contract

```text
X(station, t) = ข้อมูลย้อนหลังของ station เดียวกันจนถึง forecast_origin
y(station, t) = Data.Precipitation ของ target_week
target_week   = forecast_origin + 7 days
```

หน่วยข้อมูลอ้างอิงจาก [CORGIS Weather dataset](https://corgis-edu.github.io/corgis/csv/weather/): precipitation เป็น inch, temperature เป็น degree Fahrenheit และ wind speed เป็น mile per hour ข้อมูลปัจจุบันมี 318 สถานี, 52 สัปดาห์ในปี 2016 และ spot check เพียง 1 สัปดาห์ในปี 2017

## สิ่งที่ implement แล้ว

- Phase 0: central experiment config, explicit data contract, deterministic seeds, runtime/package metadata และ experiment naming
- Phase 1: schema/data-quality audit, target-week split, rolling-origin folds, split manifest และ excluded-sample reason codes
- Phase 2: station-safe sequence builder, weekly-gap rejection, train-only scaler/station vocabulary, tensor artifacts และ leakage/alignment tests
- Phase 3: shifted lag/rolling/expanding features, lagged weather, calendar/station/quality features, feature registry, drift report และ FEAT-001 ถึง FEAT-005 ablation
- Phase 4: unified evaluator, six baselines, regression/event/heavy-rain/slice metrics, clustered bootstrap, locked final-test protocol และ qualification gate

Phase 5–10 ยังไม่ได้ implement ตามขอบเขตงานรอบนี้

## Run

```bash
python -m pip install -r requirements.txt
python precipitation_prediction_using_simple_lstm.py \
  --data data.csv \
  --output artifacts/phase_0_4/BASE-001
```

หรือเปิด `precipitation_prediction_using_simple_lstm.ipynb` บน Google Colab แล้ว Run all

## Key outputs

ผลลัพธ์อยู่ใน `artifacts/phase_0_4/BASE-001/` เช่น:

- `data_contract.*`, `data_audit_summary.json`, `data_quality_by_split.csv`
- `split_manifest.csv`, `rolling_fold_manifest.csv`, `sequence_metadata.csv`
- `leakage_test_report.json`, `preprocessors.joblib`, `tensors/*.npz`
- `feature_registry.csv`, `feature_ablation_metrics.csv`, `feature_drift_report.csv`
- `metrics_summary.csv`, `fold_metrics.csv`, `fixed_split_metrics.csv`
- `BASELINE_BENCHMARK_REPORT.md`, `MODEL_QUALIFICATION_CHECKLIST.md`
- evaluation plots, prediction tables, model artifact และ SHA-256 artifact manifest

## Tests

```bash
pytest -q
```

## Data limitation

`2017-01-01` เป็น one-week out-of-time sanity check เท่านั้น ห้ามสรุปเป็น performance ตลอดปี 2017 หรือใช้เลือก feature, threshold และ hyperparameter
