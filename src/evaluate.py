"""Week 4: score the frozen models on the held-out 2025-26 season, once."""
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from config import CLEAN_PATH
from features import build_features
from train import score
from train_b import to_lgb

TEST_SEASON = 2025
OUT, FIG, MODELS = Path("outputs"), Path("figures"), Path("models")
EPS = 1e-6

def shot_log_loss(y,p):
    """Log loss for each individual shot (lower is better)."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def full_score(name, y, p):
    s = score(name, y, p)
    s["xg_total"] = p.sum()
    s["xg_per_goal"] = p.sum() / y.sum()
    return s

def breakdown(X, preds, by):
    """Goals, xG and log loss for each model within each group."""
    rows = []
    for level, g in X.groupby(by):
        idx, y = g.index, g["goal"].values
        row = {by: level, "shots": len(g), "goals": int(y.sum())}
        for name, p in preds.items():
            row[f"{name}_xg"] = p[idx].sum()
            row[f"{name}_logloss"] = shot_log_loss(y, p[idx]).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3)

def bootstrap_gap(X, p1, p2, n_boot=1000, seed=42):
    """Log-loss gap (p1 minus p2) with a 95% interval, resampling whole games."""
    y = X["goal"].values
    diff = shot_log_loss(y, p1) - shot_log_loss(y, p2)
    per_game = (pd.DataFrame({"g": X["game_key"].values, "d": diff})
                .groupby("g")["d"].agg(["sum", "size"]))
    sums, sizes = per_game["sum"].values, per_game["size"].values
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(sums), len(sums))
        stats.append(sums[pick].sum() / sizes[pick].sum())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return diff.mean(), lo, hi

def plot_calibration(y, preds, path):
    fig, ax = plt.subplots(figsize=(6,6))
    top = 0
    for name, p in preds.items():
        frac, mean = calibration_curve(y, p, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
        top = max(top, mean.max(), frac.max())
    ax.plot([0,top], [0, top], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Predicted xG")
    ax.set_ylabel("Actual goal rate")
    ax.set_title("Calibration on the held-out 2025-2026 season")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")

if __name__ == "__main__":
    X = build_features(pd.read_parquet(CLEAN_PATH))
    X = X[X["season_file"] == TEST_SEASON].reset_index(drop=True)
    y = X["goal"].values
    print(f"Test season 2025-26: {len(y):,} shots, {int(y.sum()):,} goals\n")

     # Load the frozen models; nothing is retrained here
    frozen = joblib.load(MODELS / "frozen.joblib")
    model_b = lgb.Booster(model_file=str(MODELS / "model_b.txt"))

    p_a = frozen["model_a"].predict_proba(X)[:, 1]
    p_b = model_b.predict(to_lgb(X, frozen["categories"]))
    if frozen ["isotonic"] is not None:
        p_b = frozen["isotonic"].predict(p_b)
    p_mp = X["mp_xg"].values
    preds = {"A": p_a, "B": p_b, "MP": p_mp}

    # 1, Headline results
    table = pd.DataFrame([
        full_score("A: logistic regression", y, p_a),
        full_score("B: LightGBM", y, p_b),
        full_score("MoneyPuck", y, p_mp),
    ]).set_index("model").round(4)
    print(table, "\n")
    table.to_csv(OUT / "week4_test_results.csv")

    #2. Calibration 
    plot_calibration(y, {"Model A": p_a, "Model B": p_b, "MoneyPuck": p_mp},
                     FIG / "calibration_test.png")

    # 3. Where each model wins or loses
    for by in ["strength", "shot_type", "is_rebound"]:
        b = breakdown(X, preds, by)
        b.to_csv(OUT / f"week4_breakdown_{by}.csv", index=False)
        print(f"--- By {by} ---")
        print(b.to_string(index=False), "\n")

    # 4. Is the gap real? (negative = first model is better)
    for label, p1, p2 in [("B minus MoneyPuck", p_b, p_mp), ("B minus A", p_b, p_a)]:
        mean, lo, hi = bootstrap_gap(X, p1, p2)
        print(f"{label}: {mean:+.5f} (95% interval {lo:+.5f} to {hi:+.5f})")