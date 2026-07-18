# Experiment Naming Convention

ใช้รูปแบบ `PREFIX-NNN` และห้าม reuse identifier สำหรับ configuration คนละชุด

- `BASE-001`: statistical/tree baseline benchmark
- `GRU-001`: GRU experiment (Phase 5; ยังไม่ implement)
- `LSTM-EMB-001`: LSTM + station embedding (Phase 6; ยังไม่ implement)
- `TCN-001`: causal TCN experiment (Phase 7; ยังไม่ implement)

ทุก run metadata ต้องเก็บ experiment ID, model config, feature version, split version, seed, package versions, runtime และ metrics
