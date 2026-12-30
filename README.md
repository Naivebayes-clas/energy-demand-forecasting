# Energy Demand Forecasting

Two independent forecasting tracks sharing one methodological spine: strict
chronological evaluation, persistence baselines reported alongside learned
models, negative predictions clipped only at scoring time, and explicit
provenance caveats in every results file.

|                          | Track A — Buildings                      | Track B — LV Feeder               |
| ------------------------ | ---------------------------------------- | --------------------------------- |
| Directory                | `buildings_bdg2/`                        | `feeder_npg/`                     |
| Dataset                  | Building Data Genome Project 2           | NPG Aggregated Smart Meter Usage  |
| Asset                    | 2 commercial buildings (Cockatoo, Mouse) | LV feeder `7642596-B`, NE England |
| Horizon                  | One-step-ahead (1 h)                     | 48-hour hourly profile            |
| Models                   | Persistence, weekly, XGBoost, LightGBM   | Persistence, weekly, LightGBM     |
| Headline result          | Test MAE 3.72 kWh, WAPE ≈ 1 %            | Provisional — see caveats         |
| Status                   | ✅ Stable, 9/9 tests pass                 | 🚧 Provisional                    |
| Reproducible from clone? | Yes                                      | No — NPG data not redistributed   |

## Shared methodology

- **Chronological splits with purging.** Track B applies a 48-hour embargo
  between blocks so one origin's target window never overlaps the next split.
- **Baselines always shown.** Persistence (lag-24) and weekly seasonal
  persistence (lag-168) are scored next to every learned model.
- **Honest zero handling.** Genuine zero-demand readings are kept as valid
  targets; missing readings stay `NaN` and are excluded from scoring rather
  than silently imputed as zero.
- **Clipping counted, not hidden.** Raw negative forecasts are tallied in the
  metrics before being clipped to zero.

## Track A quick start

```
cd buildings_bdg2
pip install -r requirements-training-lock.txt
python src/train.py
pytest -v
```

Outputs land in `docs/` (metrics JSON, prediction CSV, diagnostic plots) and
`models/`.

## Track B caveats — read before citing any number

Track B results carry `_PROVISIONAL` suffixes deliberately:

1. The half-hour meter timestamp **start/end convention is unverified**, so
   every result is computed twice under both interpretations
   (`start_labelled`, `end_labelled`) and reported separately.
2. The assumption that the 00Z ECMWF IFS run is **available at 06Z is an
   assumed conservative delay**, not a verified publication timestamp.
3. Coverage is one feeder over a limited historical period.
4. Weather contribution is assessed by a **validation-only ablation**; the
   test split is never used for feature selection.

NPG raw and processed data are gitignored for licensing and size reasons, so
Track B cannot be reproduced from a fresh clone without obtaining the dataset
from Energy Systems Catapult separately.

## Not version-controlled

Raw and processed data for both tracks, model artefacts (`*.pkl`), MLflow
stores, and `.cdsapirc` credentials are excluded by `.gitignore`.
