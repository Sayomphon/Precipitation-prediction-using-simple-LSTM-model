# Weekly Precipitation Forecasting — Model Update Plan

เอกสารฉบับนี้เป็นแผนพัฒนาโปรเจกต์จาก Simple LSTM เดิม ไปสู่ระบบพยากรณ์ปริมาณฝนแบบ panel time series ที่สามารถทดลอง เปรียบเทียบ และรันซ้ำบน Google Colab ได้

| รายการ | ค่า |
|---|---|
| Version | 1.0 |
| วันที่จัดทำ | 2026-07-18 |
| สถานะ | Proposed |
| Forecast objective | พยากรณ์ปริมาณฝนรายสัปดาห์ล่วงหน้า 1 สัปดาห์ สำหรับแต่ละสถานี |
| Forecast horizon | 1 week ahead |
| Forecast entity | `Station.Code` |
| Primary runtime | Google Colab |

---

## 1. Executive Summary

เป้าหมายของการ update รอบนี้ไม่ใช่การเพิ่มจำนวน LSTM units บน pipeline เดิม แต่เป็นการแก้ problem formulation และสร้าง experimentation framework ที่ถูกต้องก่อน เนื่องจากข้อมูลปัจจุบันเป็นข้อมูลรายสัปดาห์หลายสถานี หรือ weekly panel time series ไม่ใช่ daily single-series data

หลักการสำคัญของระบบใหม่คือ ทุก training sample ต้องใช้ประวัติของสถานีเดียวกันเท่านั้น โดยข้อมูลล่าสุดใน input ต้องเกิดก่อนสัปดาห์เป้าหมายเสมอ

```text
X(station, t) = ข้อมูลของ station ตั้งแต่สัปดาห์ t-lookback ถึง t-1
y(station, t) = Data.Precipitation ของ station ในสัปดาห์ t
```

แผนแบ่งออกเป็น 11 Phase ตั้งแต่ Phase 0–10:

- **Phase 0:** สร้าง data contract และ reproducibility foundation
- **Phase 1:** แก้ data split และ data quality foundation
- **Phase 2:** เปลี่ยนเป็น panel time-series pipeline
- **Phase 3:** เพิ่ม causal feature engineering
- **Phase 4:** สร้าง evaluation framework และ strong baselines
- **Phase 5:** ทดลอง GRU 32–64 units
- **Phase 6:** ทดลอง LSTM + station embedding
- **Phase 7:** ทดลอง TCN / causal Conv1D
- **Phase 8:** ทำ champion–challenger selection
- **Phase 9:** ทำ Google Colab packaging และ handoff
- **Phase 10:** วางรากฐานสำหรับ data enrichment และ production operations ระยะยาว

ลำดับนี้บังคับให้ทุกโมเดลใช้ dataset, split, features และ metrics ชุดเดียวกัน ลดความเสี่ยงจาก data leakage และทำให้ผลเปรียบเทียบมีความน่าเชื่อถือ

---

## 2. Fixed Problem Definition

### 2.1 Business objective

พยากรณ์ปริมาณฝนของแต่ละสถานีในสัปดาห์ถัดไป เพื่อรองรับ use case เช่น:

- การวางแผน logistics และ transportation
- การวางแผนกำลังการผลิตหรือ field operations
- การจัดสรรทรัพยากรของหน่วยงานสาธารณูปโภค
- การเตือนความเสี่ยงฝนหนักระดับสถานีหรือพื้นที่
- การวางแผนเกษตรและบริหารจัดการน้ำ

### 2.2 Forecast contract

ทุก prediction record ต้องมีอย่างน้อย:

| Field | ความหมาย |
|---|---|
| `station_code` | รหัสสถานีที่พยากรณ์ |
| `forecast_origin` | สัปดาห์ล่าสุดที่ใช้เป็นข้อมูล input |
| `target_week` | สัปดาห์ที่ต้องการพยากรณ์ โดยเท่ากับ `forecast_origin + 7 days` |
| `forecast_horizon_weeks` | ค่าเท่ากับ 1 |
| `y_pred` | ปริมาณฝนที่พยากรณ์ |
| `model_version` | เวอร์ชันของ model artifact |
| `feature_version` | เวอร์ชันของ feature pipeline |

ใน Phase ระยะยาวอาจเพิ่ม `rain_probability`, `p10`, `p50`, `p90` และ quality flags

### 2.3 Definition of causality

Feature ใดจะใช้ได้ก็ต่อเมื่อมีค่าพร้อมใช้งาน ณ เวลา `forecast_origin` เท่านั้น

- ใช้ได้: precipitation lag, temperature lag, wind lag, rolling statistics ที่ผ่าน `shift(1)` แล้ว
- ใช้ได้: calendar ของ `target_week` เช่น week-of-year sin/cos เพราะทราบล่วงหน้า
- ใช้ได้แบบมีเงื่อนไข: temperature/wind ของ target week เฉพาะเมื่อมาจาก weather forecast ที่มีอยู่จริงตอน inference
- ห้ามใช้: precipitation หรือ observed weather ของ target week
- ห้ามใช้: aggregate หรือ scaler ที่ fit ด้วย validation/test data

### 2.4 Current data limitation

ข้อมูลปัจจุบันมี 52 สัปดาห์ในปี 2016 และมีเพียงหนึ่งสัปดาห์ในปี 2017 ดังนั้น:

- ปี 2017 ใช้เป็น final one-week spot check เท่านั้น
- ห้ามรายงานผลว่าเป็นประสิทธิภาพตลอดปี 2017
- การประเมินหลักต้องใช้ time-based holdout และ rolling-origin backtesting ภายในปี 2016
- การสรุป seasonal generalization ระยะยาวต้องรอข้อมูลหลายปี

---

## 3. Target Architecture

```mermaid
flowchart LR
    A["Raw weekly station data"] --> B["Schema and quality validation"]
    B --> C["Sort by Station.Code and Date.Full"]
    C --> D["Causal lag and rolling features"]
    D --> E["Panel sequence builder"]
    E --> F["Time-based split by target week"]
    F --> G["Train-only preprocessing"]
    G --> H1["Statistical and tree baselines"]
    G --> H2["GRU 32–64"]
    G --> H3["LSTM plus station embedding"]
    G --> H4["TCN causal Conv1D"]
    H1 --> I["Unified evaluation harness"]
    H2 --> I
    H3 --> I
    H4 --> I
    I --> J["Champion model and Colab artifacts"]
```

หลักสำคัญคือ model ทุกตัวต้อง consume dataset และ split manifest เดียวกัน ไม่อนุญาตให้แต่ละ notebook สร้าง split ของตนเอง

---

## 4. Phase Overview

| Phase | เป้าหมาย | ระยะเวลาโดยประมาณ | Exit gate |
|---|---|---:|---|
| 0 | Data contract และ reproducibility | 0.5–1 วัน | กำหนด schema, seed และ config ครบ |
| 1 | Data audit และ split foundation | 1–2 วัน | ไม่มี date overlap และมี split manifest |
| 2 | Panel time-series pipeline | 2–3 วัน | ไม่มี sequence ข้ามสถานี/ข้าม gap |
| 3 | Causal feature engineering | 2–3 วัน | ทุก feature ผ่าน availability/leakage tests |
| 4 | Evaluation และ baselines | 2 วัน | มี repeatable benchmark report |
| 5 | GRU 32–64 | 2–3 วัน | เปรียบเทียบกับ baseline ครบทุก fold |
| 6 | LSTM + station embedding | 2–3 วัน | วัดประโยชน์ของ station representation ได้ |
| 7 | TCN / causal Conv1D | 2–3 วัน | วัด accuracy/latency เทียบ sequence models ได้ |
| 8 | Champion–challenger selection | 1–2 วัน | เลือก model ด้วยเกณฑ์ที่กำหนดล่วงหน้า |
| 9 | Colab packaging และ handoff | 1–2 วัน | Run-all จาก clean Colab สำเร็จ |
| 10 | Data enrichment และ operations | ต่อเนื่อง | มี roadmap สำหรับ production-grade forecasting |

รวม effort สำหรับ core update ประมาณ 15–21 person-days ขึ้นกับจำนวน experiment และคุณภาพข้อมูลที่พบระหว่างดำเนินงาน

---

## 5. Phase 0 — Data Contract and Reproducibility Foundation

### เป้าหมาย

สร้างกติกากลางที่ทุก Phase ต้องใช้ เพื่อป้องกันการเปลี่ยน target, split หรือ metric โดยไม่ตั้งใจระหว่างทดลอง

### งานที่ต้องทำ

1. สร้าง experiment configuration กลาง เช่น:

   ```python
   CONFIG = {
       "forecast_horizon_weeks": 1,
       "lookback_weeks": 8,
       "station_key": "Station.Code",
       "date_key": "Date.Full",
       "target": "Data.Precipitation",
       "random_seed": 42,
       "rain_threshold": 0.0,
       "heavy_rain_quantile": 0.90,
   }
   ```

2. บันทึก unit ของ precipitation ให้ชัดเจนใน data contract ห้ามอนุมานจากชื่อคอลัมน์
3. กำหนด global random seed สำหรับ Python, NumPy และ TensorFlow
4. เปิด deterministic behavior เท่าที่ Colab/TensorFlow รองรับ
5. บันทึก package versions และ runtime metadata ทุกครั้ง
6. กำหนด naming convention ของ experiments เช่น `BASE-001`, `GRU-001`, `LSTM-EMB-001`, `TCN-001`
7. สร้าง run metadata ที่บันทึก model config, feature version, split version, runtime และ metrics

### Deliverables

- Experiment config section ใน Colab notebook
- Data contract table
- Reproducibility checklist
- Experiment naming convention

### Acceptance criteria

- Run ซ้ำด้วย seed เดิมให้ผลใกล้เคียงกันภายใน tolerance ที่กำหนด
- ทุก metric report ระบุ split, feature version และ model config
- Target unit และ forecast horizon ถูกระบุอย่างชัดเจน

---

## 6. Phase 1 — Data Audit and Time-Split Foundation

### เป้าหมาย

ยืนยันคุณภาพ weekly panel data และสร้าง split ที่ไม่มี temporal leakage ก่อนสร้าง sequence หรือ feature

### งานที่ต้องทำ

1. Parse `Date.Full` เป็น datetime และตรวจ consistency กับ `Date.Year`, `Date.Month`, `Date.Week of`
2. ตรวจ uniqueness ของ `(Station.Code, Date.Full)`
3. ตรวจจำนวนสถานี จำนวนสัปดาห์ และ coverage ต่อสถานี
4. ตรวจ gap ของแต่ละสถานี โดยช่วงปกติต้องห่าง 7 วัน
5. ตรวจ missing values, invalid wind direction, outliers และค่าฝนติดลบ
6. สร้าง data quality report แยก train/validation/test
7. สร้าง split จาก `target_week` ไม่ใช่จาก row index
8. บันทึก split manifest เพื่อให้ทุกโมเดลใช้รายการ sample เดียวกัน

### Proposed final development split

| Split | Target weeks | การใช้งาน |
|---|---|---|
| Train | ถึง 2016-09-04 | Fit model และ preprocessing |
| Validation | 2016-09-11 ถึง 2016-10-30 | Hyperparameter/model selection |
| Final test | 2016-11-06 ถึง 2016-12-25 | Locked model comparison |
| 2017 spot check | 2017-01-01 | One-week out-of-time sanity check |

Final test และ 2017 spot check ห้ามใช้เลือก feature, threshold หรือ hyperparameter

### Rolling-origin backtesting

ใช้ expanding-window folds สำหรับวัดความเสถียร:

| Fold | Train target weeks | Validation | Evaluation window |
|---|---|---|---|
| Fold 1 | Week 1–28 | Week 29–32 | Week 33–36 |
| Fold 2 | Week 1–32 | Week 33–36 | Week 37–40 |
| Fold 3 | Week 1–36 | Week 37–40 | Week 41–44 |

สัปดาห์ 45–52 เก็บเป็น final test และไม่ใช้ระหว่าง tuning

### Data quality policy

- ห้าม sequence ข้าม station
- ห้าม sequence ข้าม weekly gap
- ไม่ interpolate precipitation target
- Weather feature อาจ impute ได้เฉพาะวิธีที่เป็น causal เช่น forward fill ภายในสถานีและมี maximum gap ที่กำหนด
- เพิ่ม missingness indicator หากมีการ impute
- Outlier ของ precipitation ไม่ควรถูกลบทันที ต้องตรวจว่าเป็น extreme rainfall จริงหรือ data error

### Deliverables

- Data audit summary
- Split manifest ที่มี `station_code`, `target_week`, `split`, `fold`
- Data quality rules
- รายการ excluded samples พร้อม reason code

### Acceptance criteria

- ไม่มี target week ซ้ำข้าม split
- ไม่มี date overlap ระหว่าง train/validation/final test
- ทุก excluded sample อธิบายเหตุผลได้
- จำนวน sample ต่อ station และ split ถูก report

---

## 7. Phase 2 — Panel Time-Series Pipeline

### เป้าหมาย

เปลี่ยน data generator เดิมให้สร้าง sequence ภายในสถานีเดียวและ align target เป็นสัปดาห์ถัดไปอย่างถูกต้อง

### Panel sequence algorithm

สำหรับแต่ละ `Station.Code`:

1. Sort ด้วย `Date.Full`
2. สร้าง time-derived columns และ causal features
3. เลือกช่วงย้อนหลัง `lookback_weeks`
4. ตรวจว่าทุก timestamp ใน window ต่อเนื่องกันครั้งละ 7 วัน
5. ใช้ข้อมูลสัปดาห์ `t-lookback ... t-1` เป็น input
6. ใช้ precipitation สัปดาห์ `t` เป็น target
7. กำหนด split จากวันที่ของ target `t`
8. บันทึก metadata ของ sample ได้แก่ station, input start, forecast origin และ target week

### Proposed tensor contract

```text
X_sequence: [n_samples, lookback_weeks, n_temporal_features]
X_station:  [n_samples, 1]
y:          [n_samples, 1]
metadata:   station_code, input_start, forecast_origin, target_week, split
```

ค่าเริ่มต้นใช้ `lookback_weeks = 8` แล้วเปรียบเทียบกับ 4, 13 และ 26 ใน Phase model tuning

### Preprocessing rules

- Fit numeric scaler บน train samples เท่านั้น
- Transform validation/test ด้วย scaler จาก train
- Fit station vocabulary บน train เท่านั้น และสงวน OOV index
- Feature ordering ต้องถูกบันทึกเป็น artifact
- ห้าม shuffle ก่อนสร้าง sequence
- หลังสร้าง sequenceแล้วสามารถ shuffle เฉพาะ training samples ระหว่าง model training

### Pipeline functions ที่ควรแยก

```text
validate_schema(data)
sort_panel(data)
build_causal_features(data, config)
build_panel_sequences(data, config)
assign_time_split(sample_metadata, split_config)
fit_preprocessors(train_samples)
transform_samples(samples, preprocessors)
```

### Required leakage and alignment tests

1. ทุก sequence มี `Station.Code` เดียว
2. ทุก timestamp ภายใน sequence ห่างกัน 7 วัน
3. `max(input_date) < target_week`
4. `target_week - forecast_origin = 7 days`
5. ค่า target ตรงกับ precipitation ของ station และ target week เดียวกัน
6. ไม่มี target column อยู่ใน input timestep ของ target week
7. Scaler และ station vocabulary ไม่เห็น validation/test ขณะ fit
8. การเปลี่ยนค่าของ future rows ต้องไม่เปลี่ยน feature ของ sample ในอดีต

### Deliverables

- Panel sequence builder ใน Colab
- Sequence metadata DataFrame
- Train/validation/test tensors
- Automated assertions และ leakage tests
- Visualization ตัวอย่าง 3–5 sequences เพื่อตรวจสอบด้วยสายตา

### Acceptance criteria

- Sequence ข้ามสถานี = 0
- Sequence ข้าม gap = 0
- Target misalignment = 0
- Date overlap ระหว่าง split = 0
- Unit tests และ notebook assertions ผ่านทั้งหมด

---

## 8. Phase 3 — Causal Feature Engineering

### เป้าหมาย

เพิ่ม predictive signal ที่พร้อมใช้งานจริงตอน inference โดยไม่ใช้ข้อมูลอนาคต

### 8.1 Feature groups

#### A. Precipitation history

- `precip_lag_1`, `precip_lag_2`, `precip_lag_3`, `precip_lag_4`
- `precip_lag_8`, `precip_lag_13`
- Rolling mean/std/max ของ 4, 8 และ 13 สัปดาห์
- Rolling median และ interquartile range
- จำนวน wet weeks ใน rolling window
- จำนวนสัปดาห์ตั้งแต่ฝนตกล่าสุด
- Trend ระหว่าง short-window mean กับ long-window mean

ทุก rolling feature ต้องใช้ `shift(1)` ก่อน rolling เสมอ

#### B. Lagged weather

- Average/max/min temperature lag 1, 2 และ 4
- Wind speed lag 1, 2 และ 4
- Wind direction sin/cos lag 1 และ 2
- Temperature range: max minus min
- Rolling temperature/wind mean และ anomaly เทียบ rolling baseline

หากไม่มี weather forecast สำหรับ target week ห้ามใช้ observed weather ของ target week

#### C. Calendar and seasonality

- `week_of_year_sin`, `week_of_year_cos`
- Month sin/cos สำหรับ baseline comparison
- Quarter หรือ season bucket
- Target-week calendar features ซึ่งทราบล่วงหน้าได้

#### D. Station context

- `Station.Code` สำหรับ embedding หรือ categorical model
- Station prior mean/median precipitation แบบ expanding และ shifted
- Station wet-week frequency แบบ expanding และ shifted
- State/city/location categories หาก coverage เพียงพอ
- ระยะยาวเพิ่ม latitude, longitude และ elevation

Station target statistics ต้องคำนวณแบบ causal หรือ fit จาก train partition เท่านั้น

#### E. Missingness and quality

- Missing indicator ต่อ feature ที่มีการ impute
- Gap length
- Station coverage ratio
- Data quality flag เพื่อวิเคราะห์ error ตามคุณภาพข้อมูล

### 8.2 Feature registry

สร้าง registry ที่บันทึกอย่างน้อย:

| Field | ความหมาย |
|---|---|
| Feature name | ชื่อ feature |
| Source columns | คอลัมน์ต้นทาง |
| Lookback | ช่วงย้อนหลังที่ใช้ |
| Available at inference | พร้อมใช้ตอนพยากรณ์หรือไม่ |
| Fit scope | train-only หรือ transform-only |
| Leakage risk | Low/Medium/High |
| Enabled version | เวอร์ชันที่เริ่มใช้ |

### 8.3 Feature ablation plan

ทดลองเพิ่ม feature แบบเป็นกลุ่มเพื่อวัด contribution:

| Experiment | Feature set |
|---|---|
| FEAT-001 | Calendar only |
| FEAT-002 | Calendar + precipitation lags |
| FEAT-003 | FEAT-002 + rolling precipitation |
| FEAT-004 | FEAT-003 + lagged weather |
| FEAT-005 | FEAT-004 + station context |

ไม่เพิ่มทุก feature พร้อมกันโดยไม่ทำ ablation เพราะจะไม่ทราบว่า feature ใดช่วยหรือสร้าง leakage

### Deliverables

- Causal feature builder
- Feature registry
- Feature ablation report
- Feature distribution comparison ระหว่าง split
- Leakage tests ของ rolling, expanding และ target encoding

### Acceptance criteria

- Feature ทุกตัวมี inference-availability definition
- Future mutation test ผ่าน
- Feature distribution drift ถูก report
- เลือก feature set ที่ชนะ baseline อย่างสม่ำเสมออย่างน้อย 2 ใน 3 rolling folds

---

## 9. Phase 4 — Evaluation Framework and Strong Baselines

### เป้าหมาย

สร้าง evaluation harness เดียวที่ทุก model ต้องใช้ และกำหนด baseline ที่ model neural network ต้องชนะ

### 9.1 Baselines

อย่างน้อยต้องมี:

1. Zero precipitation baseline
2. Global train mean
3. Station persistence: `precip_lag_1`
4. Station rolling mean 4 สัปดาห์
5. Station rolling mean 8 สัปดาห์
6. HistGradientBoosting ด้วย `absolute_error`
7. Optional CatBoost เมื่อเลือกใช้ station categorical features โดยตรง

ห้ามเลือก champion model หากยังไม่ชนะ strong non-neural baseline

### 9.2 Primary regression metrics

| Metric | บทบาท |
|---|---|
| MAE | Primary optimization metric; robust กว่า MSE |
| RMSE | วัดผลกระทบจาก large errors |
| R² | วัด performance เทียบ mean baseline |
| WAPE | สื่อสารภาพรวมเชิงธุรกิจ โดยต้อง report denominator |
| Median AE | ดู typical error โดยไม่ถูก extreme ครอบงำ |

### 9.3 Event metrics

กำหนด `RAIN_THRESHOLD` จาก unit และ business definition หากยังไม่มี ให้ใช้ `> 0` เป็น technical default และบันทึกไว้ชัดเจน

- Precision, Recall, F1 สำหรับ rain/no-rain
- PR-AUC สำหรับ model ที่ให้ occurrence score/probability
- Brier Score และ calibration curve สำหรับ probability output
- False alarm rate สำหรับ dry weeks

### 9.4 Heavy-rain metrics

ก่อนมี business threshold ให้คำนวณ threshold จาก training target เท่านั้น เช่น P90 และ P95

- Heavy-rain Recall
- Precision
- Critical Success Index หรือ CSI
- MAE/RMSE เฉพาะ heavy-rain samples
- Missed-event count แยก station และ target week

### 9.5 Slice evaluation

Report metrics แยกตาม:

- Station
- State/region
- Month/season
- Wet vs dry weeks
- Precipitation intensity bins
- Data quality/missingness bucket

ต้องแสดงทั้ง macro average across stations และ micro average across samples เพื่อไม่ให้สถานีที่มีข้อมูลมากครอบงำผลรวม

### 9.6 Statistical comparison

- Report mean, median และ standard deviation across rolling folds
- ใช้ paired bootstrap โดย cluster ตาม target week เพื่อลดปัญหา spatial correlation ระหว่างสถานีในสัปดาห์เดียวกัน
- Report confidence interval ของ MAE difference ระหว่าง challenger กับ baseline
- ห้ามตัดสินจาก single random seed หรือ single week

### 9.7 Evaluation artifacts

- Metrics summary table
- Fold-by-fold table
- True vs predicted time plot ต่อ station ตัวอย่าง
- Residual distribution
- Error by precipitation intensity
- Worst stations และ worst weeks
- Rain confusion matrix
- Heavy-rain event table
- Training curves และ runtime report

### Model qualification gate

Challenger จะผ่านเข้าสู่ final comparison เมื่อ:

1. Median MAE across folds ดีกว่า rolling-mean baseline
2. R² เป็นบวกอย่างน้อย 2 ใน 3 folds
3. ไม่มี fold ใด degrade MAE เกิน tolerance ที่กำหนดโดยไม่มีคำอธิบาย
4. Heavy-rain recall ไม่แย่กว่าค่า baseline guardrail
5. ไม่มี leakage test failure

Target เชิง stretch สำหรับ neural challenger คือ median MAE improvement อย่างน้อย 3–5% เมื่อเทียบ strong tree baseline แต่ไม่ควรบังคับเลือก neural model หากไม่ผ่าน

### Deliverables

- Unified evaluator
- Baseline benchmark report
- Locked final-test protocol
- Model qualification checklist

---

## 10. Phase 5 — GRU 32–64 Units

### เป้าหมาย

สร้าง compact neural sequence baseline ที่มี parameter น้อยกว่า LSTM และเหมาะกับ short weekly history

### Proposed architecture

```text
Sequence Input [lookback, temporal_features]
    → GRU 32 or 64 units
    → Dropout 0.1–0.3
    → Dense 16, ReLU
    → Output 1
```

### Target/loss variants

ทดลองแบบควบคุม:

1. Raw target + Huber loss + non-negative output
2. `log1p(target)` + Huber loss + `expm1` ตอน inference
3. Raw target + MAE loss

MSE ใช้เป็น metric ได้ แต่ไม่ควรเป็น loss หลักเพียงตัวเดียวเนื่องจาก target มี long tail

### Search space

| Parameter | Candidate values |
|---|---|
| GRU units | 32, 64 |
| Lookback | 4, 8, 13, 26 |
| Dropout | 0.0, 0.2, 0.3 |
| Learning rate | 0.0003, 0.001 |
| Batch size | 64, 128 |
| Dense units | 0, 16, 32 |

ใช้ search budget แบบจำกัด เช่น 12–20 configurations และเลือกจาก validation/rolling folds เท่านั้น

### Training controls

- `EarlyStopping` บน validation MAE หรือ loss ด้วย patience ประมาณ 10
- `ModelCheckpoint` เก็บ best weights
- `ReduceLROnPlateau`
- Gradient clipping เมื่อพบ exploding gradients
- อย่างน้อย 3 random seeds สำหรับ configuration ที่เข้ารอบ
- บันทึก epoch, train time, inference latency และ model size

### Ablation

- GRU without lag-engineered features
- GRU with causal feature set
- GRU 32 vs 64
- Raw vs log1p target

### Exit gate

- ผ่าน model qualification gate จาก Phase 4
- ผลดีขึ้นอย่างสม่ำเสมอ ไม่ใช่เฉพาะ station หรือ week เดียว
- Runtime เหมาะกับ Colab และ inference batch ทั้ง 318 สถานี

หาก GRU ไม่ชนะ HistGradientBoosting ให้เก็บ tree model เป็น champion และเดินหน้า Phase 6–7 เฉพาะเพื่อทดสอบสมมติฐานที่ชัดเจน

---

## 11. Phase 6 — LSTM with Station Embedding

### เป้าหมาย

ทดสอบว่าการเรียนรู้ temporal pattern ร่วมกับ station-specific representation ช่วยจัดการ spatial heterogeneity ได้หรือไม่

### Proposed multi-input architecture

```text
Sequence branch:
    Temporal Input → LSTM 32/64 → Dropout

Station branch:
    Station ID → Embedding 8/16 dimensions → Flatten

Fusion:
    Concatenate → Dense 32 ReLU → Dropout → Output 1
```

### Station vocabulary rules

- Fit station lookup บน train เท่านั้น
- มี OOV index สำหรับ station ที่ไม่เคยเห็น
- บันทึก station vocabulary เป็น artifact
- ประเมิน two scenarios แยกกัน:
  - Known-station forecasting: ทุกสถานีมี history ใน train
  - Unseen-station robustness: hold out บางสถานีเพื่อวัดข้อจำกัดของ embedding

Embedding เหมาะกับ known stations แต่จะ generalize ไปสถานีใหม่ได้ไม่ดีหากไม่มี latitude, longitude, elevation หรือ metadata อื่น จึงต้อง report limitation นี้อย่างชัดเจน

### Experiments

| ID | Variant |
|---|---|
| LSTM-EMB-001 | LSTM 32 without embedding |
| LSTM-EMB-002 | LSTM 32 + embedding 8 |
| LSTM-EMB-003 | LSTM 64 + embedding 8 |
| LSTM-EMB-004 | LSTM 64 + embedding 16 |
| LSTM-EMB-005 | Best variant + state/location features |

### Regularization

- Dropout หลัง LSTM และ fusion dense layer
- L2 regularization ใน dense layers เมื่อพบ overfitting
- ไม่เพิ่ม stacked LSTM จนกว่าหนึ่ง layer จะชนะ baseline อย่างชัดเจน
- หลีกเลี่ยง recurrent dropout หากทำให้ Colab GPU path ช้าลงมาก โดยเริ่มจาก standard dropout

### Exit gate

- Station embedding ให้ uplift ที่วัดได้เทียบ LSTM without embedding
- Macro MAE across stations ดีขึ้น ไม่ใช่ดีขึ้นเฉพาะสถานีที่มี pattern ง่าย
- Unseen-station limitation ถูกวัดและบันทึก
- Model complexity มีเหตุผลรองรับเมื่อเทียบ GRU และ tree baseline

---

## 12. Phase 7 — TCN / Causal Conv1D

### เป้าหมาย

สร้าง challenger ที่เรียนรู้ local temporal pattern และ multi-scale dependencies ด้วย causal convolution ซึ่ง train parallel ได้และมักเร็วกว่า recurrent models

### Proposed architecture

```text
Sequence Input
    → Causal Conv1D, filters 32, kernel 3, dilation 1
    → Residual Block
    → Causal Conv1D, filters 32, kernel 3, dilation 2
    → Residual Block
    → Causal Conv1D, filters 32/64, kernel 3, dilation 4
    → Global Average Pooling or last valid timestep
    → Dense 16 ReLU
    → Output 1
```

ต้องคำนวณ receptive field ให้ครอบคลุม lookback ทั้งหมด สำหรับ lookback 8–13 สัปดาห์ dilation 1, 2, 4 มักเพียงพอ แต่ต้อง verify จาก architecture จริง

### Search space

| Parameter | Candidate values |
|---|---|
| Filters | 32, 64 |
| Kernel size | 2, 3 |
| Dilations | `[1,2,4]`, `[1,2,4,8]` |
| Residual blocks | 2, 3 |
| Dropout | 0.1, 0.2, 0.3 |
| Lookback | 8, 13, 26 |

### Experiments

- TCN without station context
- TCN + station embedding หาก Phase 6 พิสูจน์ว่า embedding มีประโยชน์
- TCN raw target vs log1p target
- TCN runtime เทียบ GRU/LSTM ใน batch เดียวกัน

### Exit gate

- Causal padding ถูกตรวจด้วย future-mutation test
- Receptive field ครอบคลุม lookback
- Accuracy ผ่าน Phase 4 gate
- Report training time, inference latency และ model size เทียบ GRU/LSTM

---

## 13. Phase 8 — Champion–Challenger Selection

### เป้าหมาย

เลือก model ที่เหมาะที่สุดจากผลหลาย folds, หลาย seeds, operational metrics และต้นทุน ไม่ใช่เลือกจาก validation loss ต่ำสุดครั้งเดียว

### Comparison matrix

| Dimension | Baseline/HGB | GRU | LSTM + Embedding | TCN |
|---|---:|---:|---:|---:|
| Median fold MAE | Required | Required | Required | Required |
| RMSE/R² | Required | Required | Required | Required |
| Heavy-rain recall/CSI | Required | Required | Required | Required |
| Macro station MAE | Required | Required | Required | Required |
| Training time | Required | Required | Required | Required |
| Batch inference latency | Required | Required | Required | Required |
| Artifact size | Required | Required | Required | Required |
| Explainability | High | Medium | Medium | Medium |
| New-station behavior | Test | Test | Critical limitation | Test |

### Selection policy

1. เลือก primary metric เป็น median fold MAE
2. ใช้ heavy-rain recall/CSI เป็น guardrail
3. ใช้ macro station MAE ป้องกัน model bias ต่อบางสถานี
4. หากความแม่นยำต่างกันน้อยกว่าความไม่แน่นอนทางสถิติ ให้เลือก model ที่ง่ายและต้นทุนต่ำกว่า
5. ห้ามเลือก neural model เพียงเพราะ architecture ซับซ้อนกว่า
6. Lock champion ก่อนเปิด final test weeks 45–52
7. ใช้ 2017-01-01 เป็น sanity check ไม่ใช่หลักฐานของ full-year generalization

### Deliverables

- Model comparison report
- Champion decision record
- Error analysis และ known limitations
- Model card ฉบับแรก

---

## 14. Phase 9 — Google Colab Packaging and Handoff

### เป้าหมาย

ให้ผู้ใช้งานเปิด notebook ใหม่ กด Run all และได้ data validation, training, evaluation และ artifacts โดยไม่ต้องแก้ path หลายจุด

### Proposed notebook structure

1. Objective and configuration
2. Environment/version check
3. Imports and random seeds
4. Data upload หรือ Google Drive mount
5. Schema validation and data audit
6. Time split and split manifest
7. Causal feature generation
8. Panel sequence generation and tests
9. Baseline training
10. GRU training
11. LSTM + embedding training
12. TCN training
13. Unified evaluation
14. Champion comparison
15. Save artifacts and prediction examples

เพื่อควบคุม runtime สามารถใช้ flags:

```python
RUN_BASELINES = True
RUN_GRU = True
RUN_LSTM_EMBEDDING = False
RUN_TCN = False
FAST_DEV_RUN = False
```

### Artifacts ที่ต้องบันทึก

- Model เป็น `.keras` หรือ baseline model artifact
- Numeric scaler/preprocessor
- Station vocabulary
- Ordered feature list
- Feature config และ split config
- Metrics JSON/CSV
- Prediction CSV ที่มี station และ target week
- Training history
- Model card และ run metadata

### Colab compatibility rules

- ใช้ TensorFlow, pandas, NumPy, scikit-learn และ matplotlib เป็น core dependencies
- ใช้ TensorFlow ที่มากับ Colab เมื่อทำได้ และบันทึกเวอร์ชันที่ทดสอบผ่าน
- Optional dependency ต้องอยู่ใน install cell แยกและไม่ทำให้ baseline path ใช้งานไม่ได้
- ไม่พึ่ง local absolute path
- รองรับทั้ง file upload และ Google Drive
- มี CPU path สำหรับ baseline และ GPU path สำหรับ deep models
- มี checkpoint เพื่อป้องกัน runtime disconnect

### Acceptance criteria

- Run all สำเร็จจาก clean Colab runtime
- ไม่มี manual edit นอกจาก data source configuration
- สร้าง metrics และ artifacts ครบ
- Reload model แล้วให้ prediction ใกล้เคียงก่อน save ภายใน tolerance
- Notebook แสดง runtime และ resource usage

---

## 15. Phase 10 — Long-Term Data and Production Roadmap

### 15.1 Data expansion

ข้อจำกัดสำคัญที่สุดในระยะยาวคือมีข้อมูล temporal เพียงหนึ่งปี จึงควรเพิ่ม:

- Historical data อย่างน้อย 3–5 ปี และควรมี 5–10 ปีเมื่อสนใจ extreme rainfall
- Daily หรือ sub-daily precipitation หาก use case ต้องการเตือนภัยละเอียดกว่ารายสัปดาห์
- Humidity, pressure, cloud cover และ soil moisture
- Latitude, longitude และ elevation
- Radar reflectivity และ satellite precipitation
- Numerical Weather Prediction forecast ที่มี issue time และ lead time ชัดเจน
- สำหรับประเทศไทย: monsoon regime, tropical cyclone influence, basin/terrain และข้อมูลจากสถานีในประเทศไทย

ข้อมูล forecast covariate ต้องเก็บแบบ historical forecast หรือ forecast vintage ไม่ใช่ใช้ค่าพยากรณ์ย้อนหลังที่ถูกแก้ไขแล้ว

### 15.2 Uncertainty forecasting

หลัง point forecast เสถียร ให้เพิ่ม:

- Quantile loss สำหรับ P10/P50/P90
- Prediction interval coverage
- Calibration by station and season
- Conformal prediction เมื่อมีข้อมูลย้อนหลังเพียงพอ

### 15.3 MLOps and monitoring

- Data quality monitoring ต่อ station/week
- Feature drift และ target drift
- Performance monitoring เมื่อ actual precipitation มาถึง
- Model registry และ artifact versioning
- Scheduled retraining เมื่อมีข้อมูลใหม่
- Champion–challenger shadow evaluation
- Alert เมื่อ station mapping หรือ schema เปลี่ยน
- Rollback model version ได้

### 15.4 Governance

- Data lineage จาก source ถึง prediction
- Model card ระบุข้อจำกัด โดยเฉพาะ extreme rain และ unseen station
- Approval gate ก่อนใช้ prediction ใน safety-critical operation
- Human review สำหรับ heavy-rain alerts
- Audit log ของ model version, input snapshot และ prediction timestamp

---

## 16. Experiment Backlog

### Immediate backlog — ต้องทำก่อน deep model

- [ ] ยืนยัน unit ของ `Data.Precipitation`
- [ ] สร้าง schema/data quality report
- [ ] สร้าง target-week split manifest
- [ ] Implement panel sequence builder
- [ ] เพิ่ม station/date alignment assertions
- [ ] Implement causal lag/rolling features
- [ ] สร้าง feature registry
- [ ] สร้าง unified evaluator
- [ ] รัน zero/persistence/rolling/HGB baselines
- [ ] Lock final-test protocol

### GRU backlog

- [ ] GRU 32 baseline
- [ ] GRU 64 baseline
- [ ] Raw vs log1p target
- [ ] Lookback 4/8/13/26
- [ ] 3-seed confirmation ของ top configurations
- [ ] Error analysis by station and intensity

### LSTM + embedding backlog

- [ ] Station lookup/OOV handling
- [ ] LSTM without embedding baseline
- [ ] Embedding dimension 8/16
- [ ] Known vs unseen station evaluation
- [ ] Embedding benefit ablation

### TCN backlog

- [ ] Implement causal residual block
- [ ] Receptive-field test
- [ ] Future-mutation leakage test
- [ ] Filters/dilation search
- [ ] Runtime comparison with GRU/LSTM

### Finalization backlog

- [ ] Champion comparison report
- [ ] Locked final-test evaluation
- [ ] 2017 one-week spot check
- [ ] Model card
- [ ] Clean Colab Run-all test
- [ ] Artifact reload test

---

## 17. Risk Register

| Risk | ผลกระทบ | Mitigation |
|---|---|---|
| มีข้อมูล temporal เพียงประมาณหนึ่งปี | Seasonal generalization ต่ำ | เพิ่มหลายปีและใช้ rolling backtest |
| ปี 2017 มีเพียงหนึ่งสัปดาห์ | Test estimate ผันผวนสูง | ใช้ late-2016 locked holdout; 2017 เป็น spot check |
| Sequence ข้ามสถานี | Model เรียนรู้ row ordering แทนเวลา | Group by station และมี automated tests |
| Future weather ไม่พร้อมตอน inference | Offline metric สูงเกินจริง | ใช้ lagged weather หรือ historical forecast vintages |
| Extreme rainfall มีน้อย | Heavy-event recall ไม่เสถียร | Separate event metrics, longer history, weighted/quantile objectives |
| Station embedding overfit | ใช้ไม่ได้กับสถานีใหม่ | OOV test และเพิ่ม geographic metadata |
| Hyperparameter over-tuning | Validation overfit | Fixed search budget, rolling folds, locked final test |
| Colab runtime disconnect | Training/artifact สูญหาย | Checkpoint และ save to Drive |
| Metric เฉลี่ยซ่อนสถานีที่แย่ | Operational risk | Macro station metrics และ worst-slice report |

---

## 18. Definition of Done

Core model update จะถือว่าเสร็จเมื่อ:

1. Forecast objective เป็น weekly one-step-ahead ต่อสถานีตลอด pipeline
2. ไม่มี sequence ข้าม station หรือข้าม weekly gap
3. Target alignment และ split leakage tests ผ่านทั้งหมด
4. มี causal feature registry และ feature ablation report
5. มี baseline, GRU, LSTM + station embedding และ TCN ที่ประเมินด้วย harness เดียวกัน
6. มี rolling-fold metrics, final locked test และ 2017 spot check แยกกันชัดเจน
7. Champion ถูกเลือกจาก accuracy, robustness, operational metrics และ cost
8. Colab notebook สามารถ Run all จาก clean runtime
9. Model, preprocessors, feature config และ metrics ถูกบันทึกและ reload ได้
10. Model card ระบุข้อจำกัดของข้อมูลหนึ่งปี, extreme rain และ unseen stations

---

## 19. Recommended Execution Order

ลำดับที่แนะนำสำหรับการลงมือจริง:

```text
Phase 0–1
  → Phase 2 panel pipeline
  → Phase 3 causal features
  → Phase 4 baselines/evaluation
  → Phase 5 GRU
  → Phase 6 LSTM + embedding
  → Phase 7 TCN
  → Phase 8 champion selection
  → Phase 9 Colab packaging
  → Phase 10 data/MLOps roadmap
```

Decision gate ที่สำคัญที่สุดอยู่หลัง Phase 4: หาก baseline ยังไม่สามารถสร้าง performance ที่มีเสถียรภาพ across folds ได้ ต้องกลับไปแก้ data, objective หรือ feature availability ก่อนลงทุนใน neural architecture เพิ่มเติม
