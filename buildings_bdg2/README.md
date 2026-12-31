# Track A — Building-level one-step-ahead forecasting

Predicts the next hour of electricity demand for two commercial buildings from
the Building Data Genome Project 2 dataset, using lagged consumption, rolling
statistics, calendar encodings and local weather.

## Step by step

### 1. Load and align the raw data

Three CSVs are read from `data/raw/`: `electricity.csv` (hourly meter readings
per building), `weather.csv` (nearby station observations) and `metadata.csv`
(building properties). All three are reindexed onto a complete hourly timeline
so gaps become explicit `NaN`s instead of silently absent rows. Weather is
forward-filled for at most 24 hours; anything longer stays missing and is
flagged.

Only two buildings are configured — `Cockatoo_education_Tyler` and
`Mouse_health_Buddy` — giving 33,263 hourly rows across the study period.

### 2. Engineer features

Computed for every building independently:

- **Lags**: consumption 1, 24 and 168 hours earlier (previous hour, yesterday,
  same hour last week), each paired with an indicator recording whether that lag
  was actually observed.
- **Rolling statistics**: mean and standard deviation over the trailing 24 and
  168 hours, counts of observed readings in those windows, and hours since the
  last observation.
- **Calendar**: sine/cosine pairs for hour-of-day, day-of-week and month, plus a
  weekend flag. Cyclical encoding keeps 23:00 adjacent to 00:00.
- **Weather**: air temperature, dew point, wind speed and similar, each with a
  companion `*_missing` flag, plus a temperature anomaly against the day's mean.

Lags are computed **within each building** and shifted so no feature at time *t*
uses information from *t* or later. A test tampers with future values and asserts
the features do not change.

### 3. Split chronologically

| Split      | Rows   | Period                  | Cockatoo zero rate | Mouse zero rate |
| ---------- | ------ | ----------------------- | ------------------ | --------------- |
| Train      | 22,926 | 2016-01-08 → 2017-05-28 | 0.0 %              | 51.3 %          |
| Validation | 5,134  | 2017-05-28 → 2017-09-14 | 0.0 %              | 100.0 %         |
| Test       | 5,203  | 2017-09-14 → 2017-12-31 | 0.0 %              | 100.0 %         |

Splits are cut by timestamp, and all buildings sharing a timestamp move together
so the panel stays rectangular.

That 100 % zero rate for `Mouse_health_Buddy` is the most important fact on this
page. The meter appears to have gone permanently offline during the test window.
It is retained rather than dropped, because silently discarding it would hide a
data-quality problem — but it makes pooled metrics misleading, which is why
per-building numbers appear below.

### 4. Fit the models

Baselines come straight from the lag columns: `persistence_24h` repeats
yesterday's value, `weekly_168h` repeats the same hour last week. XGBoost and
LightGBM are trained on the pooled panel with one-hot building indicators, so a
single model serves both buildings.

### 5. Score honestly

Negative predictions are counted, then clipped to zero before scoring. Metrics
are MAE, RMSE and WAPE (error as a percentage of total actual demand). When a
building's total actual demand is zero, WAPE is undefined and recorded as `null`
rather than allowed to divide by zero.

## Results — test split, September to December 2017

| Model           | MAE (kWh) | RMSE (kWh) | WAPE (%) |
| --------------- | --------- | ---------- | -------- |
| persistence_24h | 8.30      | 17.74      | 2.22     |
| weekly_168h     | 8.00      | 16.38      | 2.14     |
| xgboost         | 3.73      | 8.14       | 1.00     |
| lightgbm        | **3.71**  | 8.21       | **0.99** |

Both learned models cut absolute error by more than half against either
baseline, and reach just under 1 % of total demand.

### Per-building scores

| Building                 | Persistence MAE | Weekly MAE | XGBoost MAE | LightGBM MAE | Zero rate |
| ------------------------ | --------------- | ---------- | ----------- | ------------ | --------- |
| Cockatoo_education_Tyler | 16.62 kWh       | 16.03 kWh  | 7.44 kWh    | **7.39 kWh** | 0 %       |
| Mouse_health_Buddy       | 0.00 kWh        | 0.00 kWh   | 0.04 kWh    | 0.05 kWh     | 100 %     |

Read these, not the pooled table. On Cockatoo — the only building with genuine
live demand in the test window — LightGBM reduces mean absolute error from
16.62 kWh to 7.39 kWh, a **56 % reduction** versus persistence.

`Mouse_health_Buddy` scores 0.00 kWh for both baselines purely because the actual
value is always zero and so is the repeated-zero forecast. That is an artefact of
a dead meter, not skill. The learned models score slightly *worse* there
(0.04–0.05 kWh) precisely because they occasionally predict positive consumption
— 933 negative raw predictions for XGBoost and 279 for LightGBM were clipped to
zero on this building.

## Known limitations

- **One live building.** Effective test-set evidence comes from a single
  building. Two buildings is a pipeline demonstration, not a generalisable
  benchmark.
- **Dead meter retained by design.** See above.
- **Numbers drift slightly across library versions.** Gradient-boosting tree
  construction is not bit-exact; repeated runs land within about 0.01 kWh of the
  figures above. Treat values as approximate. `docs/results.json` records one
  specific run.

## Layout

|                          |                                                           |
| ------------------------ | --------------------------------------------------------- |
| src/preprocess.py        | features, chronological split, zero-target preservation   |
| src/models.py            | EnergyForecaster wrapper (XGBoost / LightGBM / baselines) |
| src/train.py             | end-to-end entry point                                    |
| src/rolling_origin.py    | expanding-window evaluation, recent + transition folds    |
| src/audit_target_gaps.py | coverage audits and gap flags                             |
| src/visualize.py         | per-building forecast plots and MAE bars                  |
| api/app.py               | FastAPI single-row inference with schema validation       |
| dashboard/               | Streamlit explorer over saved outputs                     |
| tests/                   | 9 tests: API contract, split integrity, metric edge cases |

## Tests

Nine tests cover the parts most likely to break silently:

- API returns health status and the exact feature schema
- Predictions report both the raw model output and the clipped value
- Requests with a missing feature, an unknown building, or a non-finite value
  are rejected
- Lags are computed per building and zero targets survive feature engineering
- Splits are chronological and keep all buildings for a shared timestamp together
- Metrics stay finite when a building's entire target series is zero
- Negative predictions are clipped before scoring

```
pytest -v        # 9 passed
```

## Reproducibility

Verified end-to-end in a clean Python 3.13 virtual environment: installing
`requirements-training-lock.txt` plus `requirements-dev.txt` succeeds from a
fresh clone, `python src/train.py` reproduces the tables above, and `pytest -v`
reports 9/9. GitHub Actions installs this exact lockfile on a clean runner and
reports the same result on every push.

The lockfile was regenerated from a clean virtual environment after the original
turned out to be a `pip freeze` of an Anaconda base environment, full of
`/croot/` and `conda-bld/` build paths that could not install anywhere else.
