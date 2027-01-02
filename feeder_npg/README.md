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

```
python scripts/test_openmeteo_run.py --run-date 2024-08-01
```

Downloads one archived ECMWF IFS run and checks that lead times 1–48 exist and
that variable names match what the pipeline expects. This runs before any bulk
download, so a naming change surfaces immediately instead of after hundreds of
requests.

### 2. Download the weather archive

```
python scripts/download_openmeteo_runs.py \
    --start-date 2024-03-01 --end-date 2025-06-30
```

Retrieves daily 00Z runs, keeping only forecast leads 1–48. Roughly 487 files covering March 2024 through June 2025. Each file records its own issue time and lead range, which is what makes the leakage argument auditable later.

### 3. Audit feeder coverage before modelling

```
python scripts/audit_npg_candidate_feeders.py
python scripts/audit_npg_feeder_months.py --feeders 7642596-B
```

Scans every month of aggregated smart-meter data to find feeders with enough continuous history to support a 48-hour horizon. Feeder `7642596-B` was selected from this audit; monthly coverage tables are written out so the selection can be checked rather than taken on trust.

### 4. Build hourly series under both timestamp conventions

```
python scripts/build_npg_hourly_scenarios.py
python scripts/build_hourly_alignment_scenarios.py
```

Resamples half-hourly readings to hourly twice over — once assuming start-labelled intervals, once assuming end-labelled. Outputs carry `_start_labelled_PROVISIONAL` or `_end_labelled_PROVISIONAL` suffixes plus a metadata JSON recording which assumption produced them. Nothing downstream silently picks one.

### 5. Build origin × lead backtest samples

```
python scripts/build_npg_backtest_samples.py
```

For each forecast origin, keeps that origin only if all 48 leads have continuous history *and* complete targets. Origins failing the gate go into a coverage audit CSV rather than being quietly dropped, so sample loss is visible. Features at each origin use only information available at the assumed 06:00 UTC availability point — lagged meter readings plus the archived forecast for the target hour.

### 6. Evaluate against the naive reference

```
python scripts/evaluate_npg_48h.py
```

Fits one LightGBM model per scenario and scores it against the naive reference on held-out origins. Both scenarios are evaluated on the identical set of origins, so the comparison between them is apples-to-apples.

### 7. Test whether weather actually helps

```
python scripts/validation_weather_ablation.py
```

Refits the model without weather features and compares validation error. Feature importance would not settle this question — a variable can rank highly and still add nothing once correlated predictors are present. The test split is never consulted during this step.

### 8. Plot

```
python scripts/plot_npg_pilot.py
```

### Results — provisional chronological evaluation

The current saved evaluation uses 472 forecast origins common to both
timestamp-alignment scenarios. Each scenario uses the same chronological
origin split: 328 training origins, 69 validation origins, and 71 test origins,
with a 48-hour purge between split blocks. 

| Alignment scenario | Split      | Model       | MAE (kWh) | RMSE (kWh) | WAPE (%)   |
| ------------------ | ---------- | ----------- | ---------:| ----------:| ----------:|
| Start-labelled     | Validation | Persistence | 8.753     | 12.275     | 42.923     |
| Start-labelled     | Validation | Weekly      | 5.210     | 8.266      | 25.547     |
| Start-labelled     | Validation | LightGBM    | 6.971     | 8.727      | 34.185     |
| Start-labelled     | Test       | Persistence | 7.904     | 10.030     | 37.733     |
| Start-labelled     | Test       | Weekly      | **2.737** | **3.755**  | **13.068** |
| Start-labelled     | Test       | LightGBM    | 4.575     | 5.597      | 21.841     |
| End-labelled       | Validation | Persistence | 8.127     | 11.395     | 39.852     |
| End-labelled       | Validation | Weekly      | 5.200     | 8.280      | 25.500     |
| End-labelled       | Validation | LightGBM    | 6.588     | 8.057      | 32.304     |
| End-labelled       | Test       | Persistence | 7.218     | 9.211      | 34.462     |
| End-labelled       | Test       | Weekly      | **2.778** | **3.800**  | **13.262** |
| End-labelled       | Test       | LightGBM    | 4.462     | 5.448      | 21.301     |

### Interpretation

In these saved results, LightGBM improves on the one-hour persistence
baseline, but it does **not** beat the weekly seasonal baseline. Weekly
persistence has the lowest validation and test MAE in both timestamp-alignment
scenarios. Do not describe LightGBM as outperforming “the baseline” without
specifying which baseline.

The two baselines are not duplicates in this evaluation. Persistence repeats
the latest completed hourly reading available at the forecast origin; weekly
persistence uses the reading 168 hours before each forecast valid time. The
saved prediction columns differ.

These metrics are provisional historical diagnostics for one feeder. The
half-hour timestamp convention and assumed six-hour weather-run availability
delay remain unverified. Keep the two alignment scenarios separate, and do
not present these results as definitive performance claims.

### Design notes

- **Purged chronological split.** 70/15/15 by forecast origin with a 48-hour embargo matching the maximum horizon, so target windows cannot leak across boundaries.
- **Origin-level completeness gating.** An origin contributes samples only if all 48 leads have continuous history and complete targets; everything else goes to a coverage audit CSV rather than being silently dropped.
- **Common-origin intersection.** Both timestamp scenarios are evaluated on the identical set of origins so comparisons are apples-to-apples.
- **Feature groups.** Weather (7 variables) + meter history (lags 1/24/168 h, rolling means) + cyclical calendar encodings and `lead_hours`.
- **Provenance everywhere.** Every output carries a `_PROVISIONAL` suffix and a companion metadata JSON naming the assumptions that produced it.

## Data acquisition

NPG raw and processed data are gitignored for licensing and size reasons (~600 MB of Parquet). A fresh clone cannot reproduce Track B without obtaining the aggregated smart-meter dataset from Energy Systems Catapult separately. `scripts/test_tigge_download.py` additionally requires `cdsapi`, a configured `.cdsapirc`, and accepted TIGGE dataset terms.
