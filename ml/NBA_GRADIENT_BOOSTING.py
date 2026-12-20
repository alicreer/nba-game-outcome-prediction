from pathlib import Path

import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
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

print("\nGRADIENT BOOSTING — NBA PROJECT")

print("Total fixtures:", len(df))
print("Number of covariates:", len(COVARIATES))
print("Missing values:", df[COVARIATES].isna().sum().sum())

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


# ============================================================
# PART 3 — INITIAL GRADIENT BOOSTING MODEL
# ============================================================

gb = GradientBoostingClassifier(
    loss="log_loss",
    n_estimators=100,
    learning_rate=0.05,
    max_depth=2,
    min_samples_leaf=30,
    subsample=1.0,
    random_state=42
)

gb.fit(X_train, y_train)

# Predicted probabilities
p_train = gb.predict_proba(X_train)[:, 1]
p_val = gb.predict_proba(X_val)[:, 1]

# Predicted winners
pred_train = (p_train >= 0.5).astype(int)
pred_val = (p_val >= 0.5).astype(int)

print("\nGRADIENT BOOSTING — TRAINING RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_train, pred_train), 5)
)

print(
    "Log Loss:",
    round(log_loss(y_train, p_train), 5)
)

print("\nGRADIENT BOOSTING — VALIDATION RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_val, pred_val), 5)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_val, p_val), 5)
)


# ============================================================
# PART 4 — GRADIENT BOOSTING PARAMETER COMPARISON
# ============================================================

results = []

for learning_rate in [0.03, 0.05, 0.1]:
    for depth in [1, 2, 3]:
        for n_trees in [100, 200]:

            model = GradientBoostingClassifier(
                loss="log_loss",
                n_estimators=n_trees,
                learning_rate=learning_rate,
                max_depth=depth,
                min_samples_leaf=30,
                subsample=1.0,
                random_state=42
            )

            model.fit(X_train, y_train)

            p_train = model.predict_proba(X_train)[:, 1]
            p_val = model.predict_proba(X_val)[:, 1]

            results.append({
                "Learning Rate": learning_rate,
                "Depth": depth,
                "Trees": n_trees,
                "Train Log Loss": log_loss(
                    y_train, p_train, labels=[0, 1]
                ),
                "Validation Log Loss": log_loss(
                    y_val, p_val, labels=[0, 1]
                ),
                "Validation Accuracy": accuracy_score(
                    y_val, (p_val >= 0.5).astype(int)
                ),
                "ROC-AUC": roc_auc_score(y_val, p_val),
                "Brier": brier_score_loss(y_val, p_val)
            })

gb_results = pd.DataFrame(results).sort_values(
    "Validation Log Loss"
)

print("\nGRADIENT BOOSTING — TOP 10 CONFIGURATIONS")
print(gb_results.head(10).round(5).to_string(index=False))

best_gb = gb_results.iloc[0]

print("\nBEST GRADIENT BOOSTING CONFIGURATION")
print("Learning rate:", best_gb["Learning Rate"])
print("Depth:", int(best_gb["Depth"]))
print("Number of trees:", int(best_gb["Trees"]))
print("Validation log loss:",
      round(best_gb["Validation Log Loss"], 5))

gb_results.to_csv(
    OUT / "gradient_boosting_tuning.csv",
    index=False
)

# GradientBoostingClassifier(
#     loss="log_loss",
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=1,
#     min_samples_leaf=30,
#     subsample=1.0,
#     random_state=42)
