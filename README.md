# Flanders bike traffic forecast

[![CI](https://github.com/nurlan-shabayev/flanders-bike-traffic/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/flanders-bike-traffic/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/model-LightGBM-2f6fb0)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

An end-to-end pipeline that predicts **how many cyclists pass a counting station in a given hour** in Flanders, Belgium. It covers data collection, feature engineering, model training and a small web app that serves the forecasts.

<p align="center">
  <img src="reports/figures/app.png" width="95%" alt="Shiny app: expected cyclists per hour at the nearest counting stations">
</p>

Data: 150 automatic counting stations of the Flemish road agency (AWV), August 2019 to April 2026, about 5 million station-hours, joined with hourly weather, public and school holidays, and what lies around each station (schools, train stations, population density).

## Three models for three questions

| Model | Question | Uses recent counts | Where it is used |
|---|---|---|---|
| `nowcast` | How many cyclists in the next hour at this station? | yes (lags 1h, 24h, 168h and moving averages) | offline evaluation |
| `planner` | How many cyclists at this station on a future date? | no | the app |
| `new_site` | How many cyclists at a place without a counter? | no, no station id | grouped cross-validation |

Splitting the problem this way follows from one rule: **a model can only use features that will exist when it is asked for a prediction.** The nowcast model is the most accurate, but it needs last hour's count, which nobody has for next Tuesday. So the app serves the planner model.

## Results

Test period: 26 April 2025 to 30 April 2026, about 1.24 million station-hours that the models never saw during training or tuning. MAE and RMSE are in cyclists per hour.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Nowcast** (next hour, uses recent counts) | **5.12** | **12.58** | **0.934** |
| **Planner** (any future date, no recent counts) | 7.44 | 18.75 | 0.853 |
| Baseline: same hour last week | 9.64 | 25.85 | 0.720 |
| Baseline: station average for that hour | 10.74 | 26.76 | 0.710 |

New locations (5-fold cross-validation grouped by station): R² 0.14 ± 0.17, MAE 14.4 ± 3.1.

Compared with the original course project:

| | Course version | This rebuild |
|---|---|---|
| Best model with recent counts | LightGBM, R² 0.929, MAE 5.42 | LightGBM, R² 0.934, MAE 5.12 |
| Best model without recent counts | Random forest, R² 0.70 | LightGBM, R² 0.853 |
| New locations | R² 0.25 on one split of 30 stations | R² 0.14 ± 0.17 over 5 folds |

The course result for new locations came from a single lucky split. Across five folds the average is lower and one fold is below zero, so predicting traffic at a place without a counter remains an open problem.

Full tables per subset are in [`reports/metrics.md`](reports/metrics.md).

<p align="center">
  <img src="reports/figures/test_week.png" width="85%" alt="Observed and predicted counts for one week">
</p>

## Pipeline

```mermaid
flowchart LR
    A[AWV counts<br/>15-min, monthly CSV] --> D[assemble<br/>hourly table]
    B[Open-Meteo<br/>hourly weather] --> D
    C[schools, train stations,<br/>population sectors] --> E[site features]
    E --> D
    D --> F[features<br/>calendar, cyclic time,<br/>lags, moving averages]
    F --> G[train<br/>time split, tuning,<br/>baselines, grouped CV]
    G --> H[artifacts<br/>planner model,<br/>lookup tables]
    H --> I[Shiny app<br/>Docker]
```

| Step | Module | What it does |
|---|---|---|
| Download | `bikecast.download` | Fetches the monthly AWV files and context data. Skips files it already has. |
| Assemble | `bikecast.assemble` | Aggregates 15-minute counts to hours, adds weather and location features. |
| Features | `bikecast.features` | One set of functions for training **and** serving. |
| Train | `bikecast.train` | Chronological split, tuning on the latest part of the training period, evaluation, figures. |
| Serve | `bikecast.predict`, `app/app.py` | Finds the nearest stations and predicts every hour of the chosen day. |

## Decisions worth knowing

- **Chronological split on timestamps.** The first 85% of hours train the model, the last 15% test it. Splitting on rows would put the same hour partly in both sets.
- **Tuning on the most recent training data.** Parameters are chosen on the last 15% of the training period with early stopping, then the model is refit on the whole training period.
- **Lags look up exact timestamps.** When a counter is offline for a few hours, the 1-hour lag after the outage is missing instead of quietly pointing at an older hour. Moving averages exclude the current hour.
- **Offline hours are dropped, not counted as zero.** In the course version, an hour with missing 15-minute readings was summed to 0 cyclists. About a million readings were missing, so this added many false zeros.
- **Stations as a native categorical feature** instead of 150 one-hot columns.
- **New locations are tested with grouped K-fold over stations.** In the course version the best tuning setting scored R² 0.45 on 24 validation stations but 0.18 on 30 test stations, so one split is too noisy to compare models.
- **Holidays come from the date.** The app no longer asks the user whether a day is a holiday.

## Fixes compared to the course app

| Problem in the course version | Effect | Fix |
|---|---|---|
| Month encoding written as `sin(2π·month - 1/12)` in the app | The app computed a different feature than the model was trained on | Training and app share `features.add_time_features`, and a test checks they match |
| App filled last hour's count with a historical average | The model received inputs it never saw in that form | App serves the planner model, which needs no recent counts |
| App served the random forest (R² 0.88) | Not the best model | Serves LightGBM |
| App loaded a 4-million-row CSV at start-up | Slow start, large deploy | Precomputed lookup table of about 90k rows |
| Map marker for the second station used the wrong column | Marker in the wrong place | Fixed |

## Run it

```bash
git clone https://github.com/nurlan-shabayev/flanders-bike-traffic.git
cd flanders-bike-traffic
python -m venv .venv && source .venv/bin/activate
make setup
```

**Quick try without downloads** (synthetic data with the real schema):

```bash
make synthetic
make app          # http://localhost:8000
```

**Full pipeline:**

```bash
make all          # download, assemble, train, app-data
make app
```

The first `assemble` run calls the Open-Meteo archive for every station and can hit the free rate limit. It caches per station, so just run it again later and it continues where it stopped. If you have the weather cache from the course project, import it with `python -m bikecast.assemble --legacy-weather-cache path/to/weather_cache`.

**Docker:**

```bash
make docker       # builds the image and serves the app on port 8000
```

**Tests:** `make test` runs the linter and the tests. They check that history features never use the current or future hour, that train and test periods do not overlap, that the app builds exactly the training features, and the whole pipeline end to end on synthetic data.

## Project structure

```
src/bikecast/
  config.py        paths, sources, constants
  download.py      raw data download
  weather.py       Open-Meteo archive (cached) and forecast
  calendar_be.py   Belgian public holidays, Flemish school holidays
  assemble.py      hourly table and site features
  features.py      feature engineering shared by training and serving
  train.py         tuning, evaluation, reports
  app_data.py      lookup tables for the app
  predict.py       serving logic
  synthetic.py     fake data for tests and quick tries
app/app.py         Shiny for Python app
tests/             pytest
```

## Limitations

- The nowcast model is not deployed because the AWV data is published per month, not live.
- Predictions for places without a counter are weak (R² 0.14 on average across five folds, ranging from -0.08 to 0.37). Location features alone explain only part of the difference between stations.
- Beyond 15 days ahead, the app uses the historical average weather for that month and hour.
- A few extreme counts (up to 9,901 cyclists in one hour) look like sensor errors and are kept as they are.

## Data sources

| Data | Source |
|---|---|
| Bicycle counts | [AWV fietstellingen](https://www.vlaanderen.be/datavindplaats/catalogus/fietstellingen-awv) |
| Weather | [Open-Meteo](https://open-meteo.com/) historical and forecast API |
| Schools | [Onderwijs Vlaanderen](https://data-onderwijs.vlaanderen.be/onderwijsaanbod/) |
| Train stations | [iRail stations](https://github.com/iRail/stations) |
| Population and statistical sectors | [Statbel](https://statbel.fgov.be/en/open-data) |

The data is not stored in this repository. Each source keeps its own license.

## Credits

This started as a group project for *Modern Data Analytics* at KU Leuven (2025–2026) with Janne Goes and Tom Quisenaerts. In the original project I worked on the exploratory analysis, preprocessing and feature engineering, and the gradient boosting models. Data collection, the random forest baseline and the first version of the app were written by my teammates.

This repository is my own rebuild of the full pipeline as an installable package, with the fixes listed above, tests, CI and a Docker image.
