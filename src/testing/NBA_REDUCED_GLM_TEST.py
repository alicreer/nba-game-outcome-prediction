
# ============================================================
# DAY 4 — REDUCED BINOMIAL GLM EXPERIMENT
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

# ============================================================
# 1. LOAD DATA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

nba = pd.read_csv(
    DATA / "NBA_covariates_complete.csv"
)

nba["game_date"] = pd.to_datetime(nba["game_date"])

# ============================================================
# 2. DEFINE MODEL COVARIATES
# ============================================================

core = [
    "X1_season_points_diff",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X9_elo_diff",
    "X11_home_b2b",
    "X12_away_b2b"
]

x3 = "X3_point_diff16"
x10 = "X10_opponent_adjusted_diff16"

full = [
    "X1_season_points_diff",
    "X2_prev_season_h2h",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X6_turnovers_diff",
    "X7_effective_fg_diff",
    "X8_rebounds_diff",
    "X9_elo_diff",
    "X10_opponent_adjusted_diff16",
    "X11_home_b2b",
    "X12_away_b2b"
]

models = {
    "A: X3 + X10": core + [x3, x10],
    "B: X3 only": core + [x3],
    "C: Neither": core,
    "D: Full 12": full
}

# ============================================================
# 3. CHRONOLOGICAL SPLIT
# ============================================================

train = nba[
    nba["season"].isin(["2022-23", "2023-24"])
].copy()

valid = nba[
    nba["season"] == "2024-25"
].copy()

assert not train.empty
assert not valid.empty
assert train["game_date"].max() < valid["game_date"].min()

print("\nDATA SPLIT")
print("Training:", len(train))
print("Validation:", len(valid))

# ============================================================
# 4. FIT AND EVALUATE EACH GLM
# ============================================================

results = []
coefficients = []

for name, variables in models.items():

    X_train = sm.add_constant(
        train[variables],
        has_constant="add"
    )

    X_valid = sm.add_constant(
        valid[variables],
        has_constant="add"
    )

    y_train = train["home_win"]
    y_valid = valid["home_win"]

    model = sm.GLM(
        y_train,
        X_train,
        family=sm.families.Binomial()
    ).fit()

    probabilities = model.predict(X_valid)

    probabilities = np.clip(
        probabilities, 1e-10, 1 - 1e-10
    )

    predictions = (probabilities >= 0.5).astype(int)

    results.append({
        "Model": name,
        "Covariates": len(variables),
        "Accuracy": accuracy_score(
            y_valid, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid, probabilities
        ),
        "Log Loss": log_loss(
            y_valid, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_valid, probabilities
        )
    })

    # Examine X3 and X10 coefficients after refitting
    for variable in [x3, x10]:
        if variable in variables:
            coefficients.append({
                "Model": name,
                "Covariate": variable,
                "Coefficient": model.params[variable],
                "Std Error": model.bse[variable],
                "P-value": model.pvalues[variable]
            })

# ============================================================
# 5. DISPLAY RESULTS
# ============================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "Log Loss"
).reset_index(drop=True)

print("\nREDUCED GLM MODEL COMPARISON")
print(
    comparison.round(5).to_string(index=False)
)

coefficient_table = pd.DataFrame(coefficients)

print("\nX3 AND X10 COEFFICIENT COMPARISON")
print(
    coefficient_table.round(5).to_string(index=False)
)

# ============================================================
# 6. SAVE RESULTS
# ============================================================

comparison.to_csv(
    DATA / "NBA_reduced_GLM_comparison.csv",
    index=False
)

coefficient_table.to_csv(
    DATA / "NBA_X3_X10_coefficients.csv",
    index=False
)

print("\nEXPERIMENT COMPLETE")
