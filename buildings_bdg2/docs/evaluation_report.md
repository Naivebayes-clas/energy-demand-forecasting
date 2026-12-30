# Energy Forecasting Evaluation

**Evaluation:** expanding_window_rolling_origin
**Forecast horizon:** one_step_ahead

> Results are reported separately by evaluation track. Do not combine recent and transition scores into one headline metric.

## Interpretation and limitations

- This is a **one-step-ahead** evaluation, not a 48-hour-ahead forecast.
- Missing target readings are excluded from scoring, not treated as zero.
- MAE/RMSE are scored after clipping negative predictions to zero.
- `negative_raw_predictions` counts predictions below zero **before clipping**; it is a diagnostic count, not an error metric.
- WAPE is not defined for a building/fold whose actual target sum is zero.
- Fold standard deviation is variation across folds, not a confidence interval.
- The historical test period was previously inspected. It is diagnostic, not an untouched final holdout.
- A future final-holdout claim requires later, previously unused data.

## Recent evaluation

Recent fixed-length validation windows ending before the previously inspected test period.

| Fold      | Model           | Overall MAE | Overall RMSE | Overall WAPE | Target coverage                   | Negative raw predictions* |
| --------- | ---------------:| -----------:| ------------:| ------------:| ---------------------------------:| -------------------------:|
| recent_01 | persistence_24h | 8.710       | 18.198       | 2.328%       | 99.9% (1342/1344 building-hours)  | 0                         |
| recent_01 | weekly_168h     | 6.367       | 13.676       | 1.702%       | 99.9% (1342/1344 building-hours)  | 0                         |
| recent_01 | xgboost         | 3.966       | 8.217        | 1.060%       | 99.9% (1342/1344 building-hours)  | 223                       |
| recent_01 | lightgbm        | 3.914       | 7.991        | 1.046%       | 99.9% (1342/1344 building-hours)  | 23                        |
| recent_02 | persistence_24h | 9.875       | 21.849       | 2.836%       | 94.3% (1268/1344 building-hours)  | 0                         |
| recent_02 | weekly_168h     | 6.748       | 13.490       | 1.938%       | 94.3% (1268/1344 building-hours)  | 0                         |
| recent_02 | xgboost         | 4.293       | 8.377        | 1.233%       | 94.3% (1268/1344 building-hours)  | 320                       |
| recent_02 | lightgbm        | 3.875       | 7.557        | 1.113%       | 94.3% (1268/1344 building-hours)  | 46                        |
| recent_03 | persistence_24h | 8.515       | 18.382       | 2.283%       | 100.0% (1344/1344 building-hours) | 0                         |
| recent_03 | weekly_168h     | 8.697       | 20.712       | 2.332%       | 100.0% (1344/1344 building-hours) | 0                         |
| recent_03 | xgboost         | 3.800       | 8.113        | 1.019%       | 100.0% (1344/1344 building-hours) | 216                       |
| recent_03 | lightgbm        | 3.699       | 8.012        | 0.992%       | 100.0% (1344/1344 building-hours) | 47                        |
| recent_04 | persistence_24h | 8.767       | 18.978       | 2.344%       | 100.0% (1344/1344 building-hours) | 0                         |
| recent_04 | weekly_168h     | 6.832       | 14.080       | 1.826%       | 100.0% (1344/1344 building-hours) | 0                         |
| recent_04 | xgboost         | 4.125       | 8.484        | 1.103%       | 100.0% (1344/1344 building-hours) | 240                       |
| recent_04 | lightgbm        | 4.056       | 8.409        | 1.084%       | 100.0% (1344/1344 building-hours) | 44                        |

### Per-building fold results

| Fold      | Model           | Building                 | Coverage | MAE    | RMSE   | Zero-target rate | Negative raw predictions* |
| --------- | --------------- | ------------------------ | --------:| ------:| ------:| ----------------:| -------------------------:|
| recent_01 | persistence_24h | Cockatoo_education_Tyler | 99.7%    | 17.446 | 25.755 | 0.000%           | 0                         |
| recent_01 | persistence_24h | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_01 | weekly_168h     | Cockatoo_education_Tyler | 99.7%    | 12.753 | 19.355 | 0.000%           | 0                         |
| recent_01 | weekly_168h     | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_01 | xgboost         | Cockatoo_education_Tyler | 99.7%    | 7.864  | 11.628 | 0.000%           | 0                         |
| recent_01 | xgboost         | Mouse_health_Buddy       | 100.0%   | 0.078  | 0.165  | 100.000%         | 223                       |
| recent_01 | lightgbm        | Cockatoo_education_Tyler | 99.7%    | 7.746  | 11.308 | 0.000%           | 0                         |
| recent_01 | lightgbm        | Mouse_health_Buddy       | 100.0%   | 0.094  | 0.179  | 100.000%         | 23                        |
| recent_02 | persistence_24h | Cockatoo_education_Tyler | 88.7%    | 21.010 | 31.870 | 0.000%           | 0                         |
| recent_02 | persistence_24h | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_02 | weekly_168h     | Cockatoo_education_Tyler | 88.7%    | 14.355 | 19.677 | 0.000%           | 0                         |
| recent_02 | weekly_168h     | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_02 | xgboost         | Cockatoo_education_Tyler | 88.7%    | 9.060  | 12.218 | 0.000%           | 0                         |
| recent_02 | xgboost         | Mouse_health_Buddy       | 100.0%   | 0.066  | 0.136  | 100.000%         | 320                       |
| recent_02 | lightgbm        | Cockatoo_education_Tyler | 88.7%    | 8.166  | 11.023 | 0.000%           | 0                         |
| recent_02 | lightgbm        | Mouse_health_Buddy       | 100.0%   | 0.069  | 0.114  | 100.000%         | 46                        |
| recent_03 | persistence_24h | Cockatoo_education_Tyler | 100.0%   | 17.031 | 25.996 | 0.000%           | 0                         |
| recent_03 | persistence_24h | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_03 | weekly_168h     | Cockatoo_education_Tyler | 100.0%   | 17.394 | 29.291 | 0.000%           | 0                         |
| recent_03 | weekly_168h     | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_03 | xgboost         | Cockatoo_education_Tyler | 100.0%   | 7.545  | 11.473 | 0.000%           | 0                         |
| recent_03 | xgboost         | Mouse_health_Buddy       | 100.0%   | 0.055  | 0.087  | 100.000%         | 216                       |
| recent_03 | lightgbm        | Cockatoo_education_Tyler | 100.0%   | 7.356  | 11.331 | 0.000%           | 0                         |
| recent_03 | lightgbm        | Mouse_health_Buddy       | 100.0%   | 0.041  | 0.054  | 100.000%         | 47                        |
| recent_04 | persistence_24h | Cockatoo_education_Tyler | 100.0%   | 17.533 | 26.838 | 0.000%           | 0                         |
| recent_04 | persistence_24h | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_04 | weekly_168h     | Cockatoo_education_Tyler | 100.0%   | 13.665 | 19.911 | 0.000%           | 0                         |
| recent_04 | weekly_168h     | Mouse_health_Buddy       | 100.0%   | 0.000  | 0.000  | 100.000%         | 0                         |
| recent_04 | xgboost         | Cockatoo_education_Tyler | 100.0%   | 8.195  | 11.998 | 0.000%           | 0                         |
| recent_04 | xgboost         | Mouse_health_Buddy       | 100.0%   | 0.055  | 0.096  | 100.000%         | 240                       |
| recent_04 | lightgbm        | Cockatoo_education_Tyler | 100.0%   | 8.073  | 11.891 | 0.000%           | 0                         |
| recent_04 | lightgbm        | Mouse_health_Buddy       | 100.0%   | 0.039  | 0.052  | 100.000%         | 44                        |

Fold-level standard deviations, if shown in the CSV summary, describe variation across the evaluated folds. They are **not confidence intervals**.

## Transition evaluation

Calendar-month folds covering the historical transition period. Interpret separately from recent folds.

| Fold               | Model           | Overall MAE | Overall RMSE | Overall WAPE | Target coverage                  | Negative raw predictions* |
| ------------------ | ---------------:| -----------:| ------------:| ------------:| --------------------------------:| -------------------------:|
| transition_2016_09 | persistence_24h | 9.170       | 19.903       | 2.285%       | 99.2% (1429/1440 building-hours) | 0                         |
| transition_2016_09 | weekly_168h     | 9.694       | 17.144       | 2.415%       | 99.2% (1429/1440 building-hours) | 0                         |
| transition_2016_09 | xgboost         | 12.060      | 15.415       | 3.005%       | 99.2% (1429/1440 building-hours) | 3                         |
| transition_2016_09 | lightgbm        | 12.017      | 15.681       | 2.994%       | 99.2% (1429/1440 building-hours) | 0                         |
| transition_2016_10 | persistence_24h | 9.993       | 21.600       | 2.577%       | 97.6% (1452/1488 building-hours) | 0                         |
| transition_2016_10 | weekly_168h     | 7.836       | 14.312       | 2.021%       | 97.6% (1452/1488 building-hours) | 0                         |
| transition_2016_10 | xgboost         | 3.754       | 7.484        | 0.968%       | 97.6% (1452/1488 building-hours) | 21                        |
| transition_2016_10 | lightgbm        | 3.682       | 7.604        | 0.949%       | 97.6% (1452/1488 building-hours) | 210                       |
| transition_2016_11 | persistence_24h | 9.946       | 19.886       | 2.535%       | 99.1% (1427/1440 building-hours) | 0                         |
| transition_2016_11 | weekly_168h     | 10.369      | 20.890       | 2.643%       | 99.1% (1427/1440 building-hours) | 0                         |
| transition_2016_11 | xgboost         | 6.293       | 11.165       | 1.604%       | 99.1% (1427/1440 building-hours) | 46                        |
| transition_2016_11 | lightgbm        | 4.734       | 9.127        | 1.207%       | 99.1% (1427/1440 building-hours) | 38                        |
| transition_2016_12 | persistence_24h | 6.409       | 16.585       | 1.863%       | 91.0% (1354/1488 building-hours) | 0                         |
| transition_2016_12 | weekly_168h     | 16.235      | 31.351       | 4.718%       | 91.0% (1354/1488 building-hours) | 0                         |
| transition_2016_12 | xgboost         | 85.585      | 200.159      | 24.870%      | 91.0% (1354/1488 building-hours) | 33                        |
| transition_2016_12 | lightgbm        | 5.375       | 10.474       | 1.562%       | 91.0% (1354/1488 building-hours) | 39                        |
| transition_2017_01 | persistence_24h | 8.163       | 18.335       | 2.189%       | 97.6% (1453/1488 building-hours) | 0                         |
| transition_2017_01 | weekly_168h     | 9.740       | 17.367       | 2.612%       | 97.6% (1453/1488 building-hours) | 0                         |
| transition_2017_01 | xgboost         | 5.397       | 22.290       | 1.447%       | 97.6% (1453/1488 building-hours) | 89                        |
| transition_2017_01 | lightgbm        | 4.436       | 8.777        | 1.189%       | 97.6% (1453/1488 building-hours) | 27                        |

### Per-building fold results

| Fold               | Model           | Building                 | Coverage | MAE     | RMSE    | Zero-target rate | Negative raw predictions* |
| ------------------ | --------------- | ------------------------ | --------:| -------:| -------:| ----------------:| -------------------------:|
| transition_2016_09 | persistence_24h | Cockatoo_education_Tyler | 100.0%   | 17.612  | 27.861  | 0.000%           | 0                         |
| transition_2016_09 | persistence_24h | Mouse_health_Buddy       | 98.5%    | 0.597   | 3.178   | 84.485%          | 0                         |
| transition_2016_09 | weekly_168h     | Cockatoo_education_Tyler | 100.0%   | 15.196  | 22.637  | 0.000%           | 0                         |
| transition_2016_09 | weekly_168h     | Mouse_health_Buddy       | 98.5%    | 4.106   | 8.486   | 84.485%          | 0                         |
| transition_2016_09 | xgboost         | Cockatoo_education_Tyler | 100.0%   | 7.603   | 11.677  | 0.000%           | 0                         |
| transition_2016_09 | xgboost         | Mouse_health_Buddy       | 98.5%    | 16.586  | 18.452  | 84.485%          | 3                         |
| transition_2016_09 | lightgbm        | Cockatoo_education_Tyler | 100.0%   | 7.503   | 11.559  | 0.000%           | 0                         |
| transition_2016_09 | lightgbm        | Mouse_health_Buddy       | 98.5%    | 16.601  | 18.971  | 84.485%          | 0                         |
| transition_2016_10 | persistence_24h | Cockatoo_education_Tyler | 96.9%    | 20.125  | 30.653  | 0.000%           | 0                         |
| transition_2016_10 | persistence_24h | Mouse_health_Buddy       | 98.3%    | 0.000   | 0.000   | 100.000%         | 0                         |
| transition_2016_10 | weekly_168h     | Cockatoo_education_Tyler | 96.9%    | 15.781  | 20.310  | 0.000%           | 0                         |
| transition_2016_10 | weekly_168h     | Mouse_health_Buddy       | 98.3%    | 0.000   | 0.000   | 100.000%         | 0                         |
| transition_2016_10 | xgboost         | Cockatoo_education_Tyler | 96.9%    | 7.291   | 10.613  | 0.000%           | 0                         |
| transition_2016_10 | xgboost         | Mouse_health_Buddy       | 98.3%    | 0.266   | 0.404   | 100.000%         | 21                        |
| transition_2016_10 | lightgbm        | Cockatoo_education_Tyler | 96.9%    | 7.210   | 10.787  | 0.000%           | 0                         |
| transition_2016_10 | lightgbm        | Mouse_health_Buddy       | 98.3%    | 0.202   | 0.297   | 100.000%         | 210                       |
| transition_2016_11 | persistence_24h | Cockatoo_education_Tyler | 100.0%   | 17.048  | 26.025  | 0.000%           | 0                         |
| transition_2016_11 | persistence_24h | Mouse_health_Buddy       | 98.2%    | 2.713   | 10.411  | 96.322%          | 0                         |
| transition_2016_11 | weekly_168h     | Cockatoo_education_Tyler | 100.0%   | 19.162  | 28.460  | 0.000%           | 0                         |
| transition_2016_11 | weekly_168h     | Mouse_health_Buddy       | 98.2%    | 1.414   | 7.481   | 96.322%          | 0                         |
| transition_2016_11 | xgboost         | Cockatoo_education_Tyler | 100.0%   | 8.824   | 13.514  | 0.000%           | 0                         |
| transition_2016_11 | xgboost         | Mouse_health_Buddy       | 98.2%    | 3.716   | 8.102   | 96.322%          | 46                        |
| transition_2016_11 | lightgbm        | Cockatoo_education_Tyler | 100.0%   | 7.938   | 11.585  | 0.000%           | 0                         |
| transition_2016_11 | lightgbm        | Mouse_health_Buddy       | 98.2%    | 1.471   | 5.608   | 96.322%          | 38                        |
| transition_2016_12 | persistence_24h | Cockatoo_education_Tyler | 83.7%    | 13.930  | 24.450  | 0.000%           | 0                         |
| transition_2016_12 | persistence_24h | Mouse_health_Buddy       | 98.3%    | 0.000   | 0.000   | 100.000%         | 0                         |
| transition_2016_12 | weekly_168h     | Cockatoo_education_Tyler | 83.7%    | 33.679  | 45.527  | 0.000%           | 0                         |
| transition_2016_12 | weekly_168h     | Mouse_health_Buddy       | 98.3%    | 1.368   | 7.357   | 100.000%         | 0                         |
| transition_2016_12 | xgboost         | Cockatoo_education_Tyler | 83.7%    | 185.812 | 295.081 | 0.000%           | 0                         |
| transition_2016_12 | xgboost         | Mouse_health_Buddy       | 98.3%    | 0.166   | 0.201   | 100.000%         | 33                        |
| transition_2016_12 | lightgbm        | Cockatoo_education_Tyler | 83.7%    | 11.517  | 15.440  | 0.000%           | 0                         |
| transition_2016_12 | lightgbm        | Mouse_health_Buddy       | 98.3%    | 0.140   | 0.162   | 100.000%         | 39                        |
| transition_2017_01 | persistence_24h | Cockatoo_education_Tyler | 96.8%    | 15.574  | 25.814  | 0.000%           | 0                         |
| transition_2017_01 | persistence_24h | Mouse_health_Buddy       | 98.5%    | 0.884   | 3.436   | 89.905%          | 0                         |
| transition_2017_01 | weekly_168h     | Cockatoo_education_Tyler | 96.8%    | 16.898  | 23.897  | 0.000%           | 0                         |
| transition_2017_01 | weekly_168h     | Mouse_health_Buddy       | 98.5%    | 2.710   | 6.082   | 89.905%          | 0                         |
| transition_2017_01 | xgboost         | Cockatoo_education_Tyler | 96.8%    | 9.637   | 31.464  | 0.000%           | 0                         |
| transition_2017_01 | xgboost         | Mouse_health_Buddy       | 98.5%    | 1.232   | 3.526   | 89.905%          | 89                        |
| transition_2017_01 | lightgbm        | Cockatoo_education_Tyler | 96.8%    | 7.748   | 11.776  | 0.000%           | 0                         |
| transition_2017_01 | lightgbm        | Mouse_health_Buddy       | 98.5%    | 1.182   | 4.058   | 89.905%          | 27                        |

Fold-level standard deviations, if shown in the CSV summary, describe variation across the evaluated folds. They are **not confidence intervals**.

## Data-gap audit

Run `python src/audit_target_gaps.py --config configs/default.json` to generate raw-meter monthly coverage and contiguous missing-hour reports. Review missing readings separately from valid zero readings.
