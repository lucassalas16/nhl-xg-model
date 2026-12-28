"""Week 3: LightGBM (Model B) with game-grouped CV, tuning, calibration, and freezing."""
from pathlib import Path
import itertools
import random

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold, cross_val_predict

from config import CLEAN_PATH
from features import build_features, NUMERIC, BINARY, CATEGORICAL
from train import TRAIN_SEASONS, make_logreg, score

FEATURES = NUMERIC + BINARY + CATEGORICAL
OUT, FIG, MODELS = Path("outputs"), Path("figures"), Path("models")
for d in (OUT, FIG, MODELS):
    d.mkdir(exist_ok=True)

BASE_PARAMS = {"objective": "binary", "metric": "binary_logloss",
               "learning_rate": 0.05, "verbose": -1, "seed": 42}

def to_lgb(X, categories):
    """Feature table in LightGBM's format, with fixed category lists."""
    D = X[FEATURES].copy()
    for c in CATEGORICAL:
        D[c] = pd.Categorical(D[c], categories=categories[c])
    return D

def sweep(D, y, folds, n_configs=20):
    """Try 20 random settings; early stopping picks the number of trees for each."""
    grid ={"num_leaves": [15, 31, 63],
           "min_child_samples": [50, 200, 500],
           "lambda_l2": [0.0, 1.0, 10.0],
           "feature_fraction": [0.7, 0.85, 1.0]}
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    random.Random(42).shuffle(combos)

    rows = []
    for i, combo in enumerate(combos[:n_configs], 1):
        res = lgb.cv({**BASE_PARAMS, **combo}, lgb.Dataset(D, y),
                     num_boost_round=3000, folds=folds,
                     callbacks=[lgb.early_stopping(100, verbose=False)])
        key = [k for k in res if k.endswith("binary_logloss-mean")][0]
        best, n = min(res[key]), int(np.argmin(res[key])) + 1
        rows.append({**combo, "cv_log_loss": best, "n_rounds": n})
        print(f"[{i:2d}/{n_configs}] {combo} -> {best:.5f} at {n} trees")
    return pd.DataFrame(rows).sort_values("cv_log_loss").reset_index(drop=True)

def oof_predict(D, y, folds, params, n_rounds):
     """Out-of-fold predictions: every shot is predicted by a model that never saw its game."""
     oof = np.zeros(len(y))
     for tr, va in folds:
         m = lgb.train(params, lgb.Dataset(D.iloc[tr], y[tr]), num_boost_round=n_rounds)
         oof[va] = m.predict(D.iloc[va])
     return oof 

def new_isotonic():
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)

def crossfit_isotonic(p, y, folds):
    """Calibrate each fold using only the other folds, so the check stays honest."""
    out = np.zeros(len(y))
    for tr, va in folds:
        out[va] = new_isotonic().fit(p[tr], y[tr]).predict(p[va])
    return out
def plot_calibration(y, preds, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    top = 0
    for name, p in preds.items():
        frac, mean = calibration_curve(y, p, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
        top = max(top,mean.max(), frac.max())
    ax.plot([0, top], [0,top], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Predicted xG")
    ax.set_ylabel("Actual goal rate")
    ax.set_title("Calibration, out-of-fold (2022-2024)")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")

def plot_importance(model, D, path, n=5000):
     """Mean absolute SHAP value per feature, from LightGBM's built-in TreeSHAP."""
     sample = D.sample(n, random_state=0)
     contrib = model.predict(sample, pred_contrib=True)[:, :-1]
     imp = pd.Series(np.abs(contrib).mean(axis=0), index=D.columns).sort_values()
     fig, ax = plt.subplots(figsize=(7,5))
     imp.plot.barh(ax=ax)
     ax.set_xlabel("Mean |SHAP value| (log-odds)")
     ax.set_title("Model B: what drives xG")
     fig.savefig(path, dpi=150, bbox_inches="tight")
     return imp.sort_values(ascending=False)

if __name__ == "__main__":
    X = build_features(pd.read_parquet(CLEAN_PATH))
    X = X[X["season_file"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    y, groups = X["goal"].values, X["game_key"].values
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))

    categories = {c: sorted(X[c].unique()) for c in CATEGORICAL}
    D = to_lgb(X, categories)

    #1. Tuning sweep
    results = sweep(D, y, folds)
    results.to_csv(OUT / "week3_sweep.csv", index=False)
    best = results.iloc[0]
    params = {**BASE_PARAMS, 
              "num_leaves": int(best["num_leaves"]),
              "min_child_samples": int(best["min_child_samples"]),
              "lambda_l2": float(best["lambda_l2"]),
              "feature_fraction": float(best["feature_fraction"])}
    n_rounds = int(best["n_rounds"])
    print("\nBest settings:", params, "trees:", n_rounds)

    #2. Out-of-fold predictions for A and B on identical folds
    p_a = cross_val_predict(make_logreg(NUMERIC, CATEGORICAL, BINARY), X, y,
                            cv=folds, method="predict_proba")[:, 1]
    p_b = oof_predict(D, y, folds, params, n_rounds)
    p_b_cal = crossfit_isotonic(p_b, y, folds)
    use_iso = log_loss(y, p_b_cal) < log_loss(y, p_b)

    table = pd.DataFrame([
        score("A: logistic regression", y, p_a),
        score("B: LightGBM", y, p_b),
        score("B: LightGBM + isotonic", y, p_b_cal),
        score("MoneyPuck (only for reference)", y, X["mp_xg"].values),
    ]).set_index("model").round(4)
    print("\n", table)
    print("\nUse isotonic calibration:", use_iso)
    table.to_csv(OUT / "week3_cv_results.csv")

    plot_calibration(y, {"Model A": p_a,
                     "Model B": p_b_cal if use_iso else p_b,
                     "MoneyPuck": X["mp_xg"].values},
                FIG / "calibration_cv.png")

    # 3. Freeze: final models trained on all three training seasons
    final_b = lgb.train(params, lgb.Dataset(D, y), num_boost_round=n_rounds)
    final_b.save_model(str(MODELS / "model_b.txt"))
    joblib.dump({"model_a": make_logreg(NUMERIC, CATEGORICAL, BINARY).fit(X, y),
                                        "isotonic": new_isotonic().fit(p_b, y) if use_iso else None,
                                        "categories": categories,
                                        "params": params,
                                        "n_rounds": n_rounds},
                                        MODELS / "frozen.joblib")

    imp = plot_importance(final_b, D, FIG / "feature_importance.png")
    print("\nFeature importance:\n", imp.round(4))




