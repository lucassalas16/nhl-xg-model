"""Week 2: logistic regression baselines with game-grouped cross-validation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CLEAN_PATH
from features import build_features, BASELINE, NUMERIC, BINARY, CATEGORICAL

TRAIN_SEASONS = [2022, 2023, 2024]
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def make_logreg(num, cat=(), binary=()):
    pre = ColumnTransformer([
        ("num", StandardScaler(), list(num)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat)),
        ("bin", "passthrough", list(binary)),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))])

def score(name, y, p):
    return {"model": name,
            "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p)}

if __name__ == "__main__":
    X = build_features(pd.read_parquet(CLEAN_PATH))
    X = X[X["season_file"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    y, groups = X["goal"].values, X["game_key"].values
    cv = GroupKFold(n_splits=5)

    results = [score("Base rate (always predict avg)", y, np.full(len(y), y.mean()))]

    a0 = make_logreg(BASELINE)
    p_a0 = cross_val_predict(a0, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    results.append(score("A0: distance + angle", y, p_a0))

    a = make_logreg(NUMERIC, CATEGORICAL, BINARY)
    p_a = cross_val_predict(a, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    results.append(score("A: all features", y, p_a))

    results.append(score("MoneyPuck (just for reference)", y, X["mp_xg"]))
    
    table = pd.DataFrame(results).set_index("model").round(4)
    print(table, "\n")
    table.to_csv(OUT / "week2_cv_results.csv")

    a.fit(X, y)
    names = a.named_steps["pre"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coef": a.named_steps["lr"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs["coef"])
    coefs = coefs.sort_values("coef", ascending=False).round(3)
    coefs.to_csv(OUT / "model_a_coefficients.csv", index=False)
    print(coefs.to_string(index=False))

    pd.DataFrame({"game_key": groups, "goal": y, "p_a0": p_a0, "p_a": p_a}).to_parquet(
        "data/processed/oof_week2.parquet", index=False)
    