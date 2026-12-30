# Track B — 48-hour LV feeder forecasting (provisional)

Weather-aware hourly energy forecasts for NPG low-voltage feeder `7642596-B`
using archived ECMWF IFS single-runs joined to aggregated smart-meter data.

## ⚠️ Status: provisional

Do not cite these numbers as performance claims. Unresolved assumptions:

- Half-hour interval timestamps have an **unknown start/end convention**.
  All results are produced under both `start_labelled` and `end_labelled`
  scenarios and must be reported separately.
- The 06:00 UTC availability of the 00Z weather run is **assumed**, not
  verified against historical publication logs.
- One feeder, one limited period.

## Run order

###### 0. Optional: verify one archived Open-Meteo run works

```
python scripts/test_openmeteo_run.py
```

###### 1. Download daily ECMWF IFS runs (Mar 2024 – Jun 2025)

```
python scripts/download_openmeteo_runs.py
```

###### 2. Audit feeder coverage, then build hourly series under both conventions

```
python scripts/audit_npg_candidate_feeders.py
python scripts/audit_npg_feeder_months.py
python scripts/build_npg_hourly_scenarios.py
```

###### 3. Build origin × lead samples and evaluate vs baselines

```
python scripts/evaluate_npg_48h.py
```

###### 4. Validation-only weather ablation, then plots

```
python scripts/validation_weather_ablation.py
python scripts/analyze_validation_weather_ablation.py
python scripts/plot_npg_pilot.py
```

```
scripts/test_tigge_download.py` additionally requires `cdsapi`, a configured
`.cdsapirc`, and accepted TIGGE dataset terms.
```

## Design notes

- **Purged chronological split.** 70/15/15 by forecast origin with a 48-hour
  embargo so target windows cannot leak across boundaries.
- **Origin-level completeness gating.** An origin contributes samples only if
  all 48 leads have continuous history and complete targets; everything else
  goes to a coverage audit CSV rather than being silently dropped.
- **Common-origin intersection.** Both timestamp scenarios are evaluated on
  the identical set of origins so comparisons are apples-to-apples.
- **Feature groups.** Weather (7 vars) + meter history (lags 1/24/168 h,
  rolling means) + cyclical calendar encodings and `lead_hours`.
