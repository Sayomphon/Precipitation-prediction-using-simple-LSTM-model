# Locked Final-Test Protocol

1. ใช้ rolling folds และ fixed validation เท่านั้นสำหรับ feature/model selection
2. Freeze feature list, preprocessing, threshold policy, model config และ evaluator
3. Fit locked model ด้วย train + validation ที่ target week ไม่เกิน `2016-10-30`
4. Evaluate final test `2016-11-06` ถึง `2016-12-25` เพียงหลัง lock
5. ใช้ model เดิมตรวจ `2017-01-01` เป็น one-week spot check
6. ห้ามย้อนกลับไปเปลี่ยน feature/threshold/hyperparameter จาก final-test หรือ spot-check result
