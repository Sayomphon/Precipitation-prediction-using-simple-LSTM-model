# Data and Forecast Contract

ทุก prediction ต้องระบุ `station_code`, `forecast_origin`, `target_week`, `forecast_horizon_weeks=1`, `y_pred`, `model_version` และ `feature_version` โดย `target_week = forecast_origin + 7 days`

หน่วยข้อมูลยืนยันจาก [CORGIS Weather](https://corgis-edu.github.io/corgis/csv/weather/):

- `Data.Precipitation`: inch
- temperature columns: degree Fahrenheit
- `Data.Wind.Speed`: mile per hour
- `Data.Wind.Direction`: source extract ใช้ค่า 0–36 และ pipeline แปลงเป็น degree ด้วยตัวคูณ 10 ก่อน cyclical encoding

กติกา causality คือ feature ต้องพร้อม ณ `forecast_origin`; observed weather และ precipitation ของ target week ห้ามใช้เป็น input ส่วน target-week calendar ใช้ได้เพราะทราบล่วงหน้า

Machine-readable contract อยู่ใน artifact `data_contract.json` และ `data_contract.csv`
