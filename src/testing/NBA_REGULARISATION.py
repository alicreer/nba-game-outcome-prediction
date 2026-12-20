
# ============================================================
# DAY 4 — LASSO, RIDGE AND ELASTIC NET
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

nba = pd.read_csv(
    DATA / "NBA_covariates_complete.csv"
)

nba["game_date"] = pd.to_datetime(nba["game_date"])

# ============================================================
# 1. FINAL SEVEN COVARIATES
# ============================================================

covariates = [
    "X1_season_points_diff",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X9_elo_diff",
    "X11_home_b2b",
    "X12_away_b2b"
]

# ============================================================
# 2. CHRONOLOGICAL DEVELOPMENT FOLDS
# ============================================================

folds = [
    (["2022-23"], "2023-24"),
    (["2022-23", "2023-24"], "2024-25")
]

# In sklearn, smaller C means stronger regularisation
C_values = [0.001, 0.01, 0.1, 1, 10, 100]

configurations = []

for penalty in ["l1", "l2"]:
    for C in C_values:
        configurations.append((penalty, C, None))

for C in C_values:
    for ratio in [0.25, 0.5, 0.75]:
        configurations.append(("elasticnet", C, ratio))

# ============================================================
# 3. TUNE REGULARISATION
# ============================================================

tuning_results = []

for penalty, C, ratio in configurations:

    fold_losses = []

    for train_seasons, valid_season in folds:

        train = nba[
            nba["season"].isin(train_seasons)
        ]

        valid = nba[
            nba["season"] == valid_season
        ]

        X_train = train[covariates]
        y_train = train["home_win"]

        X_valid = valid[covariates]
        y_valid = valid["home_win"]

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty=penalty,
                C=C,
                l1_ratio=ratio,
                solver="saga",
                max_iter=20000,
                tol=1e-5,
                random_state=42
            )
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(
            X_valid
        )[:, 1]

        fold_losses.append(
            log_loss(y_valid, probabilities)
        )

    tuning_results.append({
        "Penalty": penalty,
        "C": C,
        "L1 Ratio": ratio,
        "Mean Log Loss": np.mean(fold_losses)
    })

tuning = pd.DataFrame(tuning_results)

print("\nTOP REGULARISATION CONFIGURATIONS")
print(
    tuning.sort_values("Mean Log Loss")
    .head(10)
    .round(5)
    .to_string(index=False)
)

# Best configuration within each penalty
best_configs = (
    tuning.sort_values("Mean Log Loss")
    .groupby("Penalty", as_index=False)
    .first()
)

# ============================================================
# 4. REFIT AND EVALUATE ON 2025-26
# ============================================================

train = nba[
    nba["season"].isin([
        "2022-23", "2023-24", "2024-25"
    ])
].copy()

valid = nba[
    nba["season"] == "2025-26"
].copy()

assert train["game_date"].max() < valid["game_date"].min()

X_train = train[covariates]
y_train = train["home_win"]

X_valid = valid[covariates]
y_valid = valid["home_win"]

results = []
coefficient_rows = []

def evaluate(name, probabilities):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_valid, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid, probabilities
        ),
        "Log Loss": log_loss(
            y_valid, probabilities
        ),
        "Brier": brier_score_loss(
            y_valid, probabilities
        )
    })

# Unregularised GLM baseline
glm = sm.GLM(
    y_train,
    sm.add_constant(X_train, has_constant="add"),
    family=sm.families.Binomial()
).fit()

glm_probabilities = glm.predict(
    sm.add_constant(X_valid, has_constant="add")
)

evaluate("Unregularised GLM", glm_probabilities)

for variable in covariates:
    coefficient_rows.append({
        "Model": "Unregularised GLM",
        "Covariate": variable,
        "Coefficient": glm.params[variable]
    })

# L1, L2 and Elastic Net
for _, config in best_configs.iterrows():

    penalty = config["Penalty"]
    C = float(config["C"])
    ratio = config["L1 Ratio"]

    if pd.isna(ratio):
        ratio = None
    else:
        ratio = float(ratio)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty=penalty,
            C=C,
            l1_ratio=ratio,
            solver="saga",
            max_iter=20000,
            tol=1e-5,
            random_state=42))

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_valid)[:, 1]

    evaluate(penalty.upper(), probabilities) 
    coefficients = (
        model.named_steps["logisticregression"]
        .coef_[0] )

    for variable, coefficient in zip(
        covariates, coefficients):
        coefficient_rows.append({
            "Model": penalty.upper(),
            "Covariate": variable,
            "Coefficient": coefficient})

# ============================================================
# 5. DISPLAY AND SAVE RESULTS
# ============================================================

comparison = pd.DataFrame(results)
comparison = comparison.sort_values("Log Loss")
coefficient_table = pd.DataFrame(coefficient_rows)
print("\nFINAL MODEL COMPARISON — 2025-26")
print(comparison.round(5).to_string(index=False))
print("\nREGULARISATION COEFFICIENTS")
print(
    coefficient_table.pivot(
        index="Covariate",
        columns="Model",
        values="Coefficient").round(5).to_string())

tuning.to_csv(
    DATA / "NBA_regularisation_tuning.csv",
    index=False)

comparison.to_csv(
    DATA / "NBA_regularisation_comparison.csv",
    index=False)

coefficient_table.to_csv(
    DATA / "NBA_regularisation_coefficients.csv",
    index=False)

print("\nREGULARISATION EXPERIMENT COMPLETE")
print("2026-27 test outcomes remain untouched.")
