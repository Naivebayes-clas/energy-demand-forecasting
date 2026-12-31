# Track A — Building-level one-step-ahead forecasting

Hourly electricity demand for two BDG2 buildings, predicting the next hour
from lags, rolling statistics, calendar encodings and weather.

## Results (test split, Sep–Dec 2017)

| Model           | MAE (kWh) | RMSE (kWh) | WAPE (%) |
| --------------- | --------- | ---------- | -------- |
| persistence_24h | 8.30      | 17.74      | 2.22     |
| weekly_168h     | 8.00      | 16.38      | 2.14     |
| xgboost         | 3.73      | 8.13       | 1.00     |
| lightgbm        | **3.72**  | 8.19       | **1.00** |

Aggregate MAE is diluted because `Mouse_health_Buddy` has a 100 % zero-target
rate in the test window. Per-building scores are the real signal: LightGBM
cuts Cockatoo MAE from 16.62 kWh (persistence) to 7.39 kWh.

## Layout

```
src/preprocess.py     features, chronological split, zero-target preservation
src/models.py         EnergyForecaster wrapper (XGBoost / LightGBM / baselines)
src/train.py          end-to-end entry point
src/rolling_origin.py expanding-window evaluation, recent + transition folds
src/audit_target_gaps.py  coverage audits and gap flags
src/visualize.py      per-building forecast plots and MAE bars
api/app.py            FastAPI single-row inference with schema validation
dashboard/            Streamlit explorer over saved outputs
tests/                9 tests: API contract, split integrity, metric edge cases
```

## Known limitation

`Mouse_health_Buddy` appears to have gone permanently offline during the test
period. Baselines score MAE 0.0 there by accident, which makes pooled metrics
misleading — always read per-building numbers.

## Reproducibility

Verified end-to-end in a clean Python 3.13 venv: `pip install -r
requirements-training-lock.txt -r requirements-dev.txt` installs cleanly
and `pytest -v` reports 9/9. GitHub Actions runs the same suite on every
push.

Gradient-boosting training is not bit-exact across library versions —
repeated runs land within ~0.01 kWh of the figures above. Treat numbers
as approximate; `docs/results.json` records one specific run.
