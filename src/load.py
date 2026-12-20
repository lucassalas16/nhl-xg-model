"""Load MoneyPuck shot CSVs, filter them, drop leakage, save one clean table.

Checks from 01_eda (Week 1, Session 2):
- Adjusted coordinates: 0.988 of shots on the positive-x side
- Score columns on goal rows: pre-shot
"""

from pathlib import Path
import pandas as pd 
from config import SEASONS, RAW_DIR, CLEAN_PATH, BENCHMARK, LEAKAGE_COLS

def load_all():
    frames = []
    for year in SEASONS:
        path = Path(RAW_DIR) / f"shots_{year}.csv"
        df = pd.read_csv(path, low_memory=False)
        df = df.assign(season_file=year)
        print(f"Loaded {path.name}: {len(df):,} shots")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def step(df, mask, label):
    before = len(df)
    df = df[mask]
    print(f"{label}: dropped {before - len(df):,} kept {len(df):,}")
    return df

def clean(df):
    df = step(df, df["isPlayoffGame"] == 0, "Regular season only")
    df = step(df, df["shotOnEmptyNet"] == 0, "No empty-net netters")
    df = step(df, df["period"] <= 4, "No shootouts")

    missing = [c for c in LEAKAGE_COLS if c not in df.columns]
    if missing:
        print("Leakage columns not found:", missing)
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])
    df = df.rename(columns={BENCHMARK: "mp_xg"})
    return df.reset_index(drop=True)

def summarize(df):
    s = df.groupby("season_file").agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        goal_rate=("goal", "mean"),
        mp_xg=("mp_xg", "sum"),
    )
    s["xg_per_goal"] = s["mp_xg"] / s["goals"]
    return s.round(3)

if __name__ == "__main__":
    df = clean(load_all())
    out = Path(CLEAN_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\nSaved {len(df):,} shots to {out}")
    print (summarize(df))