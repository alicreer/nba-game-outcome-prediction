from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

# ============================================================
# PART 1 — LOAD NBA DATA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "ml"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA / "NBA_covariates_complete.csv"
)

df["game_date"] = pd.to_datetime(df["game_date"])

COVARIATES = [
    "X1_season_points_diff",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X9_elo_diff",
    "X11_home_b2b",
    "X12_away_b2b"
]

print("\nRANDOM FOREST — NBA PROJECT")

print("Total fixtures:", len(df))
print("Number of covariates:", len(COVARIATES))
print("Missing values:", df[COVARIATES].isna().sum().sum())

# ============================================================
# PART 2 — TRAINING AND VALIDATION DATA
# ============================================================

train = df[
    df["season"].isin(["2022-23", "2023-24"])
].copy()

validation = df[
    df["season"] == "2024-25"
].copy()

X_train = train[COVARIATES]
y_train = train["home_win"]

X_val = validation[COVARIATES]
y_val = validation["home_win"]

print("\nTRAINING AND VALIDATION")

print("Training fixtures:", len(train))
print("Validation fixtures:", len(validation))


# ============================================================
# PART 3 — INITIAL RANDOM FOREST
# ============================================================

rf = RandomForestClassifier(
    n_estimators=300,
    criterion="gini",
    max_depth=5,
    min_samples_leaf=20,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

p_train = rf.predict_proba(X_train)[:, 1]
p_val = rf.predict_proba(X_val)[:, 1]

pred_train = (p_train >= 0.5).astype(int)
pred_val = (p_val >= 0.5).astype(int)

print("\nRANDOM FOREST — TRAINING RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_train, pred_train), 5)
)

print(
    "Log Loss:",
    round(log_loss(y_train, p_train), 5)
)

print("\nRANDOM FOREST — VALIDATION RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_val, pred_val), 5)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_val, p_val), 5)
)

print(
    "Log Loss:",
    round(log_loss(y_val, p_val), 5)
)

print(
    "Brier Score:",
    round(brier_score_loss(y_val, p_val), 5)
)

# ============================================================
# PART 4 — RANDOM FOREST PARAMETER COMPARISON
# ============================================================

results = []

for depth in [3, 5, 8, None]:
    for leaf_size in [20, 50, 100]:

        model = RandomForestClassifier(
            n_estimators=300,
            criterion="gini",
            max_depth=depth,
            min_samples_leaf=leaf_size,
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        p_train = model.predict_proba(X_train)[:, 1]
        p_val = model.predict_proba(X_val)[:, 1]

        results.append({
            "Max Depth": str(depth),
            "Min Leaf Size": leaf_size,
            "Train Log Loss": log_loss(
                y_train, p_train, labels=[0, 1]
            ),
            "Validation Log Loss": log_loss(
                y_val, p_val, labels=[0, 1]
            ),
            "Validation Accuracy": accuracy_score(
                y_val, (p_val >= 0.5).astype(int)
            ),
            "ROC-AUC": roc_auc_score(y_val, p_val)
        })

rf_results = pd.DataFrame(results).sort_values(
    "Validation Log Loss"
)

print("\nRANDOM FOREST — TOP CONFIGURATIONS")
print(rf_results.round(5).to_string(index=False))

rf_results.to_csv(
    OUT / "random_forest_tuning.csv",
    index=False
)


#RandomForestClassifier(
    #n_estimators=300,
    #criterion="gini",
    #max_depth=5,
    #min_samples_leaf=50,
    #max_features="sqrt",
    #bootstrap=True,
    #random_state=42,
    #n_jobs=-1)