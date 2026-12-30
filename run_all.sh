#!/bin/bash
# Rebuilds every result from the raw MoneyPuck CSVs in data/.
set -e
python src/load.py
python src/train.py
python src/train_b.py   # tuning sweep: roughly 10–40 minutes
python src/evaluate.py
python src/apply.py