from pathlib import Path

import pandas as pd

from xgboost import XGBClassifier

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

print("\nXGBOOST — NBA PROJECT")
print("Total fixtures:", len(df))
print("Covariates:", len(COVARIATES))
print("Missing values:", df[COVARIATES].isna().sum().sum())


# ============================================================
# PART 2 — TRAINING AND VALIDATION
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
# PART 3 — INITIAL XGBOOST MODEL
# ============================================================

xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=100,
    learning_rate=0.05,
    max_depth=2,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

p_train = xgb.predict_proba(X_train)[:, 1]
p_val = xgb.predict_proba(X_val)[:, 1]

pred_train = (p_train >= 0.5).astype(int)
pred_val = (p_val >= 0.5).astype(int)

print("\nXGBOOST — TRAINING RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_train, pred_train), 5)
)

print(
    "Log Loss:",
    round(log_loss(y_train, p_train), 5)
)

print("\nXGBOOST — VALIDATION RESULTS")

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
# PART 4 — XGBOOST PARAMETER COMPARISON
# ============================================================

results = []

for depth in [1, 2, 3]:
    for learning_rate in [0.05, 0.1]:
        for reg_lambda in [5, 15]:

            model = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=100,
                learning_rate=learning_rate,
                max_depth=depth,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=reg_lambda,
                tree_method="hist",
                random_state=42,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            p_train = model.predict_proba(X_train)[:, 1]
            p_val = model.predict_proba(X_val)[:, 1]

            results.append({
                "Depth": depth,
                "Learning Rate": learning_rate,
                "L2 Regularisation": reg_lambda,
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

xgb_results = pd.DataFrame(results).sort_values(
    "Validation Log Loss"
)

print("\nXGBOOST — TOP CONFIGURATIONS")
print(xgb_results.round(5).to_string(index=False))

best_xgb = xgb_results.iloc[0]

print("\nBEST XGBOOST CONFIGURATION")
print("Depth:", int(best_xgb["Depth"]))
print("Learning rate:", best_xgb["Learning Rate"])
print("L2 regularisation:", best_xgb["L2 Regularisation"])
print(
    "Validation log loss:",
    round(best_xgb["Validation Log Loss"], 5)
)

xgb_results.to_csv(
    OUT / "xgboost_tuning.csv",
    index=False
)

# XGBClassifier(
#     objective="binary:logistic",
#     eval_metric="logloss",
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=1,
#     min_child_weight=5,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     reg_lambda=15,
#     tree_method="hist",
#     random_state=42,
#     n_jobs=-1)