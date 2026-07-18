# Reproducibility Checklist

- [x] Central immutable `ExperimentConfig`
- [x] Python, NumPy และ TensorFlow seed (เมื่อ TensorFlow ติดตั้งอยู่)
- [x] `TF_DETERMINISTIC_OPS=1` และ deterministic-op request
- [x] Package/runtime/platform metadata ต่อ run
- [x] Train-only preprocessing artifact พร้อม feature order และ station OOV index
- [x] Same-seed HistGradientBoosting prediction comparison กับ tolerance `1e-8`
- [x] Split/feature/model config แนบกับ metric artifacts
- [x] SHA-256 manifest ของ output artifacts

GPU kernels บางชนิดของ TensorFlow อาจยังมี nondeterminism ตาม runtime/driver; Phase 0–4 baselines เป็น CPU scikit-learn และมี rerun assertion โดยตรง
