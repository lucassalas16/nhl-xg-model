"""Turn clean shots into model features, all from the shooting team's view."""
import numpy as np
import pandas as pd

SPEED_CAP = 51.2

BASELINE = ["distance", "angle"]
NUMERIC = ["distance", "angle", "time_since_last", "dist_from_last", "speed_from_last",
          "rebound_angle_change", "score_diff"]
BINARY = ["is_rebound", "is_rush", "off_wing"]
CATEGORICAL = ["shot_type", "last_event", "strength", "period_cat"]

def build_features(df): 
    out = pd.DataFrame(index=df.index)

    #location
    out["distance"] = df["shotDistance"]
    out["angle"] = df["shotAngle"].abs()

    #prior play
    out["time_since_last"] = df["timeSinceLastEvent"].clip(0,120).fillna(120)
    out["dist_from_last"] = df["distanceFromLastEvent"].clip(0,200).fillna(200)
    out["speed_from_last"] = df["speedFromLastEvent"].clip(0, SPEED_CAP).fillna(0)
    out["rebound_angle_change"] = df["shotAnglePlusRebound"].fillna(0)
    out["is_rebound"] = df["shotRebound"].fillna(0).astype(int)
    out["is_rush"] = df["shotRush"].fillna(0).astype(int)

    last = df["lastEventCategory"].fillna("UNKNOWN")
    top = last.value_counts().index[:8]
    out["last_event"] = last.where(last.isin(top), "OTHER")
    out["shot_type"] = df["shotType"].fillna("UNKNOWN")
    hand, y = df["shooterLeftRight"], df["yCordAdjusted"]
    out["off_wing"] = (((hand == 'L') & (y<0)) | ((hand == 'R') & (y>0))).astype(int)

    #state of game for shooting team
    home = df["isHomeTeam"] == 1
    own_sk = np.where(home, df["homeSkatersOnIce"], df["awaySkatersOnIce"])
    opp_sk = np.where(home, df["awaySkatersOnIce"], df["homeSkatersOnIce"])
    strength = (pd.Series(own_sk, index = df.index).fillna(5).astype(int).astype(str)
                 + "v" 
                 + pd.Series(opp_sk, index=df.index).fillna(5).astype(int).astype(str))
    common = {"5v5", "5v4", "4v5", "4v4", "3v3", "6v5", "5v3"}
    out["strength"] = strength.where(strength.isin(common), "other")

    own_g = np.where(home, df["homeTeamGoals"], df["awayTeamGoals"])
    opp_g = np.where(home, df["awayTeamGoals"], df["homeTeamGoals"])
    out["score_diff"] = np.clip(own_g - opp_g, -3, 3)

    out["period_cat"] = df["period"].astype(int).astype(str)

    #not used for features
    for c in ["goal", "mp_xg", "game_id", "season_file"]:
        out[c] = df[c]
    out["game_key"] = df["season_file"].astype(str) + "_" + df["game_id"].astype(str)
    return out
            
