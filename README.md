# Energy Demand Forecasting

Two independent forecasting projects in one repository. They share the same
engineering discipline — strictly chronological evaluation, naive baselines
reported next to every learned model, and provenance notes attached to every
result file — but they answer different questions about different data.

|                            | Track A — Buildings                                                                    | Track B — LV Feeder                                                                          |
| -------------------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Directory                  | [`buildings_bdg2/`](buildings_bdg2/)                                                   | [`feeder_npg/`](feeder_npg/)                                                                 |
| Question                   | What will this building draw next hour?                                                | What will this feeder draw over the next 48 hours?                                           |
| Dataset                    | [Building Data Genome Project 2](https://github.com/Berkeley-Lab/Data-Genome)          | [NPG Aggregated Smart Meter Usage](https://energyatlas.catapult.org.uk/) + ECMWF IFS archive |
| Asset                      | 2 commercial buildings (Cockatoo, Mouse)                                               | Low-voltage feeder `7642596-B`, north-east England (~55°N)                                   |
| Resolution                 | Hourly meter readings                                                                  | Half-hourly aggregates, resampled to hourly                                                  |
| Horizon                    | 1 hour ahead                                                                           | Leads 1–48 hours from each origin                                                            |
| Models                     | Persistence, weekly persistence, XGBoost, LightGBM                                     | Naive reference, LightGBM                                                                    |
| Headline result            | Test MAE ≈ 3.7 kWh, WAPE under 1 %; **56 % better than baseline** on the live building | Test MAE ≈ 12.1–12.7 kWh vs ≈13.2–13.4 kWh reference (**5–8 % better**)                      |
| Status                     | Stable — CI green, 9/9 tests pass                                                      | Provisional — unverified assumptions, see below                                              |
| Reproducible from a clone? | Yes                                                                                    | No — NPG data is not redistributed here                                                      |

## Why two tracks

Track A answers the easy-but-useful question: with yesterday's consumption
available, how well can we predict tomorrow's first hour? Track B answers the
harder one that grid operators actually pay for: given what we know at 06:00
this morning plus a weather forecast, what will this feeder look like across the
whole of tomorrow?

The performance gap between them is real and instructive. On Track A the learned
model cuts error by more than half against the baseline; on Track B it improves
on the naive reference by only 5–8 %. Extending the horizon from 1 hour to 48
removes the single most predictive feature — the previous hour — and aggregating
hundreds of premises onto one feeder smooths away the per-meter autocorrelation
that makes building-level forecasting tractable.

## Shared methodology

**Chronological splits only.** Every split is ordered by time. Training data
always ends before validation begins, which always ends before testing begins.
Random shuffling would let the model see the future and inflate every metric.

**Purged evaluation windows (Track B).** Track B adds a 48-hour embargo between
blocks, sized to the maximum forecast horizon, so one origin's target window can
never overlap the next block.

**Baselines are never skipped.** A naive reference is scored alongside every
learned model. A model that cannot beat "repeat what we already observed" has
not earned its place.

**Zeros are real; missing values are not.** Genuine zero-demand readings are
kept as valid targets. Missing readings stay `NaN` and are excluded from scoring
rather than silently imputed as zero. Both rates are reported.

**Clipping is counted, not hidden.** Tree models routinely emit negative
electricity forecasts. Raw negatives are tallied in the metrics before being
clipped to zero, so the count itself becomes a diagnostic.

**Weather must earn its place.** Feature importance alone does not prove weather
helps. Track B measures the contribution with an ablation run entirely on
validation data; the test split is never used for feature selection.

## Track A quick start

\`\`\`bash
cd buildings_bdg2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-training-lock.txt -r requirements-dev.txt
python src/train.py
pytest -v
\`\`\`

Outputs land in `docs/` (metrics JSON, prediction CSV, diagnostic plots) and
`models/`. GitHub Actions installs the same lockfile on a clean runner and
reports 9/9 passing.

## Track B caveats — read before citing any number

Track B outputs carry `_PROVISIONAL` suffixes deliberately. Three issues are
open:

1. **Interval timestamp convention.** Whether a half-hour reading stamped
   `00:30` describes 00:00–00:30 or 00:30–01:00 is undocumented. Every result is
   computed twice, under both interpretations, and reported separately.
2. **Weather publication delay.** The assumption that the 00Z ECMWF IFS run is
   usable at 06:00 UTC is a conservative guess, not a verified timestamp.
3. **Baseline labels do not match their definitions.** The pipeline records the
   same column twice as its two baselines, and that column is a one-hour lag —
   so neither row is genuinely 24-hour or 168-hour persistence. Documented in
   [`feeder_npg/README.md`](feeder_npg/README.md).

Do not cite Track B figures as definitive performance claims.

## Not version-controlled

Raw and processed data for both tracks, model artefacts (`*.pkl`), MLflow stores
and `.cdsapirc` credentials are excluded by `.gitignore`. NPG aggregated
smart-meter data has its own licensing terms and must be obtained from Energy
Systems Catapult directly.
