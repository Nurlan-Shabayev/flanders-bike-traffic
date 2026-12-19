"""Train and evaluate the three LightGBM models.

* nowcast   one hour ahead at known stations (uses recent counts)
* planner   any future hour at known stations (no recent counts), served by the app
* new_site  locations without a counter, evaluated with grouped cross-validation

Usage:
    python -m bikecast.train            # full grid
    python -m bikecast.train --quick    # one configuration, for smoke tests
"""

from __future__ import annotations

import argparse
import inspect
import json
from itertools import product

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from bikecast import config
from bikecast.features import TARGET, prepare_training_frame, to_model_input

GRID = {"num_leaves": [31, 63, 127], "min_child_samples": [20, 100]}
BASE_PARAMS = {
    "objective": "regression", "learning_rate": 0.05, "subsample": 0.9, "subsample_freq": 1,
    "colsample_bytree": 0.9, "random_state": config.RANDOM_STATE, "n_jobs": -1, "verbose": -1,
}


def metrics(y, pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y, pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y, pred)), 3),
        "R2": round(float(r2_score(y, pred)), 4),
        "n": len(y),
    }


def time_split(df: pd.DataFrame):
    """Split on unique timestamps so one hour never ends up in both sets."""
    times = np.sort(df["timing"].unique())
    test_start = times[int(config.TRAIN_SHARE * len(times))]
    train_times = times[times < test_start]
    valid_start = train_times[int((1 - config.VALID_SHARE) * len(train_times))]
    train = df[df["timing"] < test_start]
    test = df[df["timing"] >= test_start]
    return train, test, pd.Timestamp(valid_start), pd.Timestamp(test_start)


def _eval_kwargs(model, X_val, y_val) -> dict:
    """LightGBM 4.7 renamed eval_set to eval_X / eval_y. Support both."""
    if "eval_X" in inspect.signature(model.fit).parameters:
        return {"eval_X": X_val, "eval_y": y_val}
    return {"eval_set": [(X_val, y_val)]}


def tune_and_fit(train: pd.DataFrame, valid_start, feature_set: str, sites, quick: bool):
    """Pick parameters on the most recent part of the training period, then refit on all of it."""
    sub, valid = train[train["timing"] < valid_start], train[train["timing"] >= valid_start]
    X_sub, X_val = to_model_input(sub, feature_set, sites), to_model_input(valid, feature_set, sites)

    grid = [{"num_leaves": 63, "min_child_samples": 20}] if quick else [
        dict(zip(GRID, combo)) for combo in product(*GRID.values())
    ]
    trials = []
    for params in grid:
        model = lgb.LGBMRegressor(n_estimators=300 if quick else 3000, **BASE_PARAMS, **params)
        model.fit(X_sub, sub[TARGET], **_eval_kwargs(model, X_val, valid[TARGET]),
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        pred = np.clip(model.predict(X_val), 0, None)
        trials.append({**params, "best_iter": model.best_iteration_, **metrics(valid[TARGET], pred)})
        print(f"  {feature_set} {params} -> valid RMSE {trials[-1]['RMSE']} ({model.best_iteration_} trees)")

    best = min(trials, key=lambda t: t["RMSE"])
    n_trees = max(50, int(best["best_iter"] / (1 - config.VALID_SHARE)))  # more data, slightly more trees
    params = {k: best[k] for k in GRID}
    final = lgb.LGBMRegressor(n_estimators=n_trees, **BASE_PARAMS, **params)
    final.fit(to_model_input(train, feature_set, sites), train[TARGET])
    return final, {"params": params, "n_estimators": n_trees, "tuning": trials}


def evaluate_known(model, test: pd.DataFrame, feature_set: str, sites) -> tuple[dict, np.ndarray]:
    pred = np.clip(model.predict(to_model_input(test, feature_set, sites)), 0, None)
    seen = test["site_id"].isin(sites).to_numpy()
    res = {"all": metrics(test[TARGET], pred), "seen_stations": metrics(test[TARGET][seen], pred[seen])}
    if (~seen).sum() > 0:
        res["stations_new_in_test"] = metrics(test[TARGET][~seen], pred[~seen])
    return res, pred


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    out = {}
    naive = test["count_lag_168h"].fillna(test["count_lag_24h"])
    ok = naive.notna()
    out["same_hour_last_week"] = metrics(test[TARGET][ok], naive[ok])

    keys = ["site_id", "is_weekday", "sin_hour", "cos_hour"]
    profile = train.groupby(keys)[TARGET].mean().rename("profile")
    prof = test.join(profile, on=keys)["profile"]
    ok = prof.notna()
    out["station_hour_profile"] = metrics(test[TARGET][ok], prof[ok])
    return out


def evaluate_new_sites(df: pd.DataFrame, quick: bool, sample: float) -> dict:
    """Grouped K-fold over stations: every fold predicts stations the model never saw."""
    data = df.sample(frac=sample, random_state=config.RANDOM_STATE) if sample < 1 else df
    X = to_model_input(data, "new_site", [])
    y, groups = data[TARGET].to_numpy(), data["site_id"].to_numpy()
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        model = lgb.LGBMRegressor(n_estimators=100 if quick else 500, num_leaves=31, min_child_samples=100, **BASE_PARAMS)
        model.fit(X.iloc[tr], np.log1p(y[tr]))  # log target worked best in the original experiments
        pred = np.clip(np.expm1(model.predict(X.iloc[te])), 0, None)
        m = metrics(y[te], pred)
        m["mean_baseline_R2"] = round(float(r2_score(y[te], np.full(len(te), y[tr].mean()))), 4)
        folds.append(m)
        print(f"  new_site fold {k + 1}: R2 {m['R2']} MAE {m['MAE']}")
    r2 = np.array([f["R2"] for f in folds])
    mae = np.array([f["MAE"] for f in folds])
    return {"folds": folds, "R2_mean": round(r2.mean(), 3), "R2_sd": round(r2.std(), 3),
            "MAE_mean": round(mae.mean(), 2), "MAE_sd": round(mae.std(), 2)}


def save_figures(nowcast, test, pred_nowcast, planner) -> None:
    fig_dir = config.REPORT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for name, model in [("nowcast", nowcast), ("planner", planner)]:
        imp = pd.Series(model.booster_.feature_importance("gain"), index=model.feature_name_)
        imp = (imp / imp.sum()).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(imp.index, imp.values, color="#2f6fb0")
        ax.set_xlabel("share of total gain")
        ax.set_title(f"Top features, {name} model")
        fig.tight_layout()
        fig.savefig(fig_dir / f"importance_{name}.png", dpi=150)
        plt.close(fig)

    # one week of the busiest test station
    site = test.groupby("site_id")[TARGET].mean().idxmax()
    mask = (test["site_id"] == site).to_numpy()
    week = test[mask].head(24 * 7)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(week["timing"], week[TARGET], label="observed", color="#222")
    ax.plot(week["timing"], pred_nowcast[mask][: len(week)], label="nowcast", color="#e07b39")
    ax.set_ylabel("cyclists per hour")
    ax.set_title(f"Station {site}, first test week")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "test_week.png", dpi=150)
    plt.close(fig)


def write_report(results: dict) -> None:
    lines = ["# Results", "", f"Test period starts {results['split']['test_start']}.", "",
             "| Model | Test set | MAE | RMSE | R² |", "|---|---|---|---|---|"]
    for model in ["nowcast", "planner"]:
        for subset, m in results[model]["test"].items():
            lines.append(f"| {model} | {subset} | {m['MAE']} | {m['RMSE']} | {m['R2']} |")
    for name, m in results["baselines"].items():
        lines.append(f"| baseline: {name} | all | {m['MAE']} | {m['RMSE']} | {m['R2']} |")
    ns = results["new_site"]
    lines += ["", (f"New locations (5-fold grouped CV over stations): R² {ns['R2_mean']} ± {ns['R2_sd']}, "
                   f"MAE {ns['MAE_mean']} ± {ns['MAE_sd']}")]
    (config.REPORT_DIR / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--new-site-sample", type=float, default=0.3,
                   help="share of rows used for the grouped CV (it trains 5 models)")
    a = p.parse_args()

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building features")
    df = prepare_training_frame(pd.read_parquet(config.HOURLY_TABLE), pd.read_parquet(config.SITES_TABLE))
    df = df.dropna(subset=[TARGET])
    train, test, valid_start, test_start = time_split(df)
    sites = sorted(train["site_id"].unique().tolist())
    print(f"  train {len(train):,} rows, test {len(test):,} rows, test starts {test_start}")

    results = {"split": {"valid_start": str(valid_start), "test_start": str(test_start),
                         "n_train": len(train), "n_test": len(test)}}
    models = {}
    for fs in ["nowcast", "planner"]:
        print(f"Training {fs}")
        model, info = tune_and_fit(train, valid_start, fs, sites, a.quick)
        res, pred = evaluate_known(model, test, fs, sites)
        results[fs] = {**info, "test": res}
        models[fs] = (model, pred)
        model.booster_.save_model(str(config.ARTIFACT_DIR / f"{fs}.txt"))
        print(f"  test: {res['all']}")

    results["baselines"] = baselines(train, test)
    print("New-location model")
    results["new_site"] = evaluate_new_sites(df, a.quick, a.new_site_sample)

    meta = {"site_categories": sites, "test_start": str(test_start)}
    (config.ARTIFACT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    write_report(results)
    save_figures(models["nowcast"][0], test, models["nowcast"][1], models["planner"][0])
    print((config.REPORT_DIR / "metrics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
