# NHL Expected Goals (xG) Model

A shot-level model that estimates the probability an NHL shot becomes a goal, built from public MoneyPuck data. On the held-out 2025–26 season, the gradient-boosted model matched MoneyPuck's public xG model: **log loss 0.2179 vs 0.2191** and **AUC 0.769 vs 0.766** on the same 111,054 shots.

![Calibration on the held-out season](figures/calibration_test.png)

## What is xG?

Expected goals (xG) is the probability that a shot becomes a goal, given where and how it was taken. Adding xG over many shots shows how many goals a player or team "should" have scored, so comparing goals with xG measures finishing and goaltending.

## Data

- **Source:** [MoneyPuck shot data](https://moneypuck.com/data.htm), seasons 2022–23 through 2025–26. The data isn't included in this repo; see *Reproduce* below.
- **Shots:** unblocked shot attempts (goals, saves and misses). MoneyPuck's files exclude blocked shots.
- **Filters:** regular season only, no empty-net shots, no shootouts. 449,632 of 483,639 shots remain.
- **Split:** trained on 2022–23 to 2024–25 (338,578 shots), tested on 2025–26 (111,054 shots). The test season was scored **once**, after both models were frozen.
- MoneyPuck game IDs restart each season, so games are identified by season and game ID together.

## Avoiding leakage

A model only counts if it uses information known at the moment the puck leaves the stick. These columns were removed:

- **The outcome itself:** `goal` (the target) and `event`
- **What happened after the shot:** `shotWasOnGoal`, `shotGeneratedRebound`, `shotGoalieFroze`, `shotPlayStopped`, `shotPlayContinuedInZone`, `shotPlayContinuedOutsideZone`, `timeUntilNextEvent`
- **MoneyPuck's own predictions:** `xFroze`, `xRebound`, `xPlayContinuedInZone`, `xPlayContinuedOutsideZone`, `xPlayStopped`, `xShotWasOnGoal`. MoneyPuck's `xGoal` was kept only as a benchmark.

I verified by hand that the score columns record the score **before** each shot, so score state is safe to use as a feature.

## Features

| Group | Features |
| --- | --- |
| Location | Distance, angle (absolute) |
| Shot | Shot type, shooter handedness relative to the side of the ice |
| Sequence | Time, distance and speed since the last event; last event type; rebound flag; rebound angle change; rush flag |
| Game state | Strength from the shooting team's view (5v5, 5v4, 4v5…), score differential capped at ±3, period |

Missing sequence values were treated as "no recent event," and extreme values were capped. I checked the features by hand: rebounds score at twice the rate of other shots (12.3% vs 6.3%), and power-play shots score more often than 5v5 shots (9.6% vs 6.0%).

## Models

| Model | Description |
| --- | --- |
| A0 | Logistic regression on distance and angle only (baseline) |
| A | Logistic regression on all features |
| B | LightGBM gradient-boosted trees on all features |

- **Validation:** 5-fold cross-validation grouped by game, so shots from one game never appear in both training and validation.
- **Tuning:** 20 random settings with early stopping. The best used small trees (15 leaves), strong regularization (L2 = 10), 70% of features per tree and 593 trees. The top two settings scored within 0.00002 of each other, so the result doesn't hinge on the exact settings.
- **Calibration:** isotonic correction was tested with cross-fitting and didn't improve Model B, so the raw model is used.

## Results

**Cross-validation (2022–23 to 2024–25):**

| Model | Log loss | Brier | AUC |
| --- | --- | --- | --- |
| Always predict the average | 0.2468 | 0.0629 | 0.500 |
| A0: distance + angle | 0.2272 | 0.0605 | 0.722 |
| A: logistic regression | 0.2216 | 0.0597 | 0.750 |
| B: LightGBM | 0.2150 | 0.0581 | 0.771 |
| MoneyPuck (reference) | 0.2127 | 0.0572 | 0.777 |

**Held-out test (2025–26):**

| Model | Log loss | Brier | AUC | Total xG ÷ goals |
| --- | --- | --- | --- | --- |
| A: logistic regression | 0.2268 | 0.0610 | 0.740 | 1.061 |
| **B: LightGBM** | **0.2179** | **0.0589** | **0.769** | 1.051 |
| MoneyPuck | 0.2191 | 0.0589 | 0.766 | 1.002 |

A bootstrap over games put Model B's log-loss advantage over MoneyPuck at −0.0012 (95% interval −0.0024 to −0.00003): a slight but measurable edge. Model B's advantage over Model A was much clearer: −0.0090 (95% interval −0.0097 to −0.0083). MoneyPuck may have had access to 2025–26 data in its own model, so treat it as a reference point rather than a perfectly controlled comparison.

Model B's log loss rose only slightly from cross-validation (0.2150) to the new season (0.2179), so it generalizes to games it has never seen.

## Where the model trails

- **Power play:** MoneyPuck is much better on 5v4 shots (log loss 0.213 vs 0.295). Model B wins overall because it's stronger at 5v5 (0.200