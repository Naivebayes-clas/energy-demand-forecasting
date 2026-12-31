# Track B — 48-hour LV feeder forecasting (provisional)

Weather-aware hourly energy forecasts for low-voltage feeder `7642596-B`, drawn
from National Grid's aggregated smart-meter open data and joined to archived
ECMWF IFS single-run forecasts.

## ⚠️ Status: provisional

Do not treat the numbers below as performance claims. Three issues remain open,
documented here rather than buried:

1. **Interval timestamp convention is unknown.** Whether a half-hour reading
   stamped `00:30` covers 00:00–00:30 or 00:30–01:00 is not stated in the source
   documentation. Since the correct choice depends on how the publisher labels
   intervals, every result is computed twice — once under each interpretation —
   and reported separately. Nothing is averaged across them.
2. **Weather availability is assumed.** The pipeline assumes the 00Z ECMWF IFS
   run can be retrieved at 06:00 UTC the same day. That is a deliberately
   conservative guess, not a verified publication delay.
3. **Baseline labels do not match their definitions.** Described in detail in
   the results section. Until fixed, treat the two baseline rows as a single
   reference point.

## Step by step

### 1. Verify the weather source works

\`\`\`bash
python scripts/test_openmeteo_run.py --run-date 2024-08-01
\`\`\`

Downloads one archived ECMWF IFS run and checks that lead times 1–48 exist and
that variable names match what the pipeline expects. This runs before any bulk
download, so a naming change surfaces immediately instead of after hundreds of
requests.

### 2. Download the weather archive

\`\`\`bash
python scripts/download_openmeteo_runs.py \
    --start-date 2024-03-01 --end-date 2025-06-30```

Retrieves daily 00Z runs, keeping only forecast leads 1–48. Roughly 487 files covering March 2024 through June 2025. Each file records its own issue time and lead range, which is what makes the leakage argument auditable later.

### 3. Audit feeder coverage before modelling

```bash
python scripts/audit_npg_candidate_feeders.py
python scripts/audit_npg_feeder_months.py --feeders 7642596-B

Scans every month of aggregated smart-meter data to find feeders with enough continuous history to support a 48-hour horizon. Feeder `7642596-B` was selected from this audit; monthly coverage tables are written out so the selection can be checked rather than taken on trust.

### 4. Build hourly series under both timestamp conventions

bash

Copy

```
python scripts/build_npg_hourly_scenarios.py
python scripts/build_hourly_alignment_scenarios.py
```

Resamples half-hourly readings to hourly twice over — once assuming start-labelled intervals, once assuming end-labelled. Outputs carry `_start_labelled_PROVISIONAL` or `_end_labelled_PROVISIONAL` suffixes plus a metadata JSON recording which assumption produced them. Nothing downstream silently picks one.

### 5. Build origin × lead backtest samples

bash

Copy

```
python scripts/build_npg_backtest_samples.py
```

For each forecast origin, keeps that origin only if all 48 leads have continuous history *and* complete targets. Origins failing the gate go into a coverage audit CSV rather than being quietly dropped, so sample loss is visible. Features at each origin use only information available at the assumed 06:00 UTC availability point — lagged meter readings plus the archived forecast for the target hour.

### 6. Evaluate against the naive reference

bash

Copy

```
python scripts/evaluate_npg_48h.py
```

Fits one LightGBM model per scenario and scores it against the naive reference on held-out origins. Both scenarios are evaluated on the identical set of origins, so the comparison between them is apples-to-apples.

### 7. Test whether weather actually helps

bash

Copy

```
python scripts/validation_weather_ablation.py
python scripts/analyze_validation_weather_ablation.py
```

Refits the model without weather features and compares validation error. Feature importance would not settle this question — a variable can rank highly and still add nothing once correlated predictors are present. The test split is never consulted during this step.

### 8. Plot

bash

Copy

```
python scripts/plot_npg_pilot.py
```

## Results — provisional, both timestamp conventions

| Model                        | Aug/Sep MAE (kWh) | Aug/Sep RMSE | Jan/Jun MAE (kWh) | Jan/Jun RMSE |
| ---------------------------- | ----------------- | ------------ | ----------------- | ------------ |
| Naive reference              | 13.18             | 18.59        | 13.38             | 18.93        |
| LightGBM (weather + history) | **12.10**         | **17.18**    | **12.73**         | **18.02**    |
| Improvement                  | 8.2 %             | 7.6 %        | 4.8 %             | 4.8 %        |

### What the numbers say

LightGBM beats the naive reference in both windows, but by only **5–8 %**. That is a modest margin and worth stating plainly rather than dressing up. For context, Track A's model improves on its baseline by **56 %** on the one building with live demand.

The gap between the two tracks is expected, not a modelling failure. Track B removes the previous hour as a predictor, extends the horizon to 48 hours, and aggregates hundreds of premises onto one feeder — which smooths away exactly the per-meter autocorrelation that makes building-level forecasting easy. A 5–8 % improvement at 48-hour horizon on an aggregate feeder is a realistic result; a 56 % improvement there would be suspicious.

The two windows also differ meaningfully: August/September shows roughly 8 % improvement against January/June's 5 %, suggesting the weather signal is stronger in the shoulder season than in deep winter, when heating load may be better captured by simple persistence.

### Weather ablation — validation only

| Scenario | With weather | Without weather | Benefit |
| -------- | ------------ | --------------- | ------- |
| Aug/Sep  | 12.0996      | 12.3075         | 1.7 %   |
| Jan/Jun  | 12.7326      | 12.8742         | 1.1 %   |

Weather helps, but barely — around 1–2 %. This is the honest reading: the bulk of the model's advantage over the naive reference comes from consumption history and calendar structure, not from the forecast. Anyone claiming large weather-driven gains at this horizon on a single feeder should be treated sceptically.

## Design notes

- **Purged chronological split.** 70/15/15 by forecast origin with a 48-hour embargo matching the maximum horizon, so target windows cannot leak across boundaries.
- **Origin-level completeness gating.** An origin contributes samples only if all 48 leads have continuous history and complete targets; everything else goes to a coverage audit CSV rather than being silently dropped.
- **Common-origin intersection.** Both timestamp scenarios are evaluated on the identical set of origins so comparisons are apples-to-apples.
- **Feature groups.** Weather (7 variables) + meter history (lags 1/24/168 h, rolling means) + cyclical calendar encodings and `lead_hours`.
- **Provenance everywhere.** Every output carries a `_PROVISIONAL` suffix and a companion metadata JSON naming the assumptions that produced it.

## Data acquisition

NPG raw and processed data are gitignored for licensing and size reasons (~600 MB of Parquet). A fresh clone cannot reproduce Track B without obtaining the aggregated smart-meter dataset from Energy Systems Catapult separately. `scripts/test_tigge_download.py` additionally requires `cdsapi`, a configured `.cdsapirc`, and accepted TIGGE dataset terms.
