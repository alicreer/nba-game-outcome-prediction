from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "ml"
OUT.mkdir(parents=True, exist_ok=True)

import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

# ============================================================
# PART 1 — LOAD OUR SEVEN COVARIATES
# ============================================================

df = pd.read_csv(DATA / "NBA_covariates_complete.csv")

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

X = df[COVARIATES]
y = df["home_win"]

print("\nDATASET INFORMATION")
print("Total fixtures:", len(df))
print("Number of covariates:", X.shape[1])
print("Missing values:", X.isna().sum().sum())

print("\nFIXTURES BY SEASON")
print(df.groupby("season").size())

# ============================================================
# PART 2 — CHRONOLOGICAL TRAINING AND VALIDATION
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
print("Training home-win rate:", round(y_train.mean(), 4))
print("Validation home-win rate:", round(y_val.mean(), 4))


# ============================================================
# PART 3 — FIRST DECISION TREE
# ============================================================

tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_leaf=20,
    random_state=42
)

tree.fit(X_train, y_train)

# Predict validation probabilities
p_val = tree.predict_proba(X_val)[:, 1]

# Convert probabilities into predicted winners
pred_val = (p_val >= 0.5).astype(int)

print("\nDECISION TREE — INITIAL RESULTS")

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
    round(log_loss(y_val, p_val, labels=[0, 1]), 5)
)

print(
    "Brier Score:",
    round(brier_score_loss(y_val, p_val), 5)
)

print("\nTREE STRUCTURE")
print("Depth:", tree.get_depth())
print("Number of leaves:", tree.get_n_leaves())

# ============================================================
# PART 4 — INVESTIGATE TREE DEPTH AND OVERFITTING
# ============================================================

depth_results = []

for depth in range(1, 16):

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        min_samples_leaf=20,
        random_state=42
    )

    model.fit(X_train, y_train)

    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]

    depth_results.append({
        "Depth": depth,
        "Train Accuracy": accuracy_score(
            y_train, (p_train >= 0.5).astype(int)
        ),
        "Validation Accuracy": accuracy_score(
            y_val, (p_val >= 0.5).astype(int)
        ),
        "Train Log Loss": log_loss(
            y_train, p_train, labels=[0, 1]
        ),
        "Validation Log Loss": log_loss(
            y_val, p_val, labels=[0, 1]
        ),
        "Leaves": model.get_n_leaves()
    })

depth_results = pd.DataFrame(depth_results)

print("\nTREE DEPTH COMPARISON")
print(depth_results.round(5).to_string(index=False))

best = depth_results.loc[
    depth_results["Validation Log Loss"].idxmin()
]

print("\nBEST VALIDATION DEPTH")
print("Depth:", int(best["Depth"]))
print("Validation Log Loss:", round(best["Validation Log Loss"], 5))

depth_results.to_csv(
    OUT / "decision_tree_depth_comparison.csv",
    index=False
)

#DecisionTreeClassifier(
    #criterion="gini",
    #max_depth=3,
    #min_samples_leaf=100,
    #random_state=42)