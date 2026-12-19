# Results

Test period starts 2025-04-26 06:00:00.

| Model | Test set | MAE | RMSE | R² |
|---|---|---|---|---|
| nowcast | all | 5.119 | 12.583 | 0.9338 |
| nowcast | seen_stations | 5.205 | 12.766 | 0.934 |
| nowcast | stations_new_in_test | 2.993 | 6.619 | 0.779 |
| planner | all | 7.435 | 18.745 | 0.8531 |
| planner | seen_stations | 7.46 | 18.971 | 0.8543 |
| planner | stations_new_in_test | 6.83 | 11.863 | 0.29 |
| baseline: same_hour_last_week | all | 9.636 | 25.851 | 0.7202 |
| baseline: station_hour_profile | all | 10.738 | 26.758 | 0.71 |

New locations (5-fold grouped CV over stations): R² 0.144 ± 0.168, MAE 14.42 ± 3.13
