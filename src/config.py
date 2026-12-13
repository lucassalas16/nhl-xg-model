SEASONS = [2022, 2023, 2024, 2025]
RAW_DIR = "data"
CLEAN_PATH = "data/processed/shots_clean.parquet"

TARGET = "goal"
BENCHMARK = "xGoals"

LEAKAGE_COLS = [
    "event", "shotWasOnGoal", "shotGeneratedRebound", "shotGoalieFroze",
    "shotPlayStopped", "shotPlayContinuedInZone", "shotPlayContinuedOutsideZone",
    "timeUntilNextEvent",
    "xFroze", "xRebound", "xPlayContinuedInZone", "xPlayContinuedOutsideZone",
    "xPlayStopped", "xShotWasOnGoal",
]