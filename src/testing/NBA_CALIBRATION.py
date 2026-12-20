
# ============================================================
# DAY 4 — SECTION 9: PROBABILITY CALIBRATION
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

nba = pd.read_csv(
    DATA / "NBA_covariates_complete.csv"
)

nba["game_date"] = pd.to_datetime(nba["game_date"])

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
# 2. CHRONOLOGICAL SPLIT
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

X_train = sm.add_constant(
    train[covariates], has_constant="add"
)

X_valid = sm.add_constant(
    valid[covariates], has_constant="add"
)

y_train = train["home_win"]
y_valid = valid["home_win"]

# ============================================================
# 3. FIT SEVEN-COVARIATE GLM
# ============================================================

model = sm.GLM(
    y_train,
    X_train,
    family=sm.families.Binomial()
).fit()

probabilities = np.asarray(
    model.predict(X_valid)
)

predictions = (probabilities >= 0.5).astype(int)

# Historical home-win baseline
baseline_probability = y_train.mean()

baseline = np.full(
    len(y_valid),
    baseline_probability
)

print("\nMODEL PERFORMANCE")

print(
    "Accuracy:",
    round(accuracy_score(y_valid, predictions), 5)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_valid, probabilities), 5)
)

print(
    "Log Loss:",
    round(log_loss(y_valid, probabilities), 5)
)

print(
    "Brier:",
    round(brier_score_loss(y_valid, probabilities), 5)
)

print("\nHOME-WIN BASELINE")

print("Historical home-win rate:",
      round(baseline_probability, 5))

print("Baseline log loss:",
      round(log_loss(y_valid, baseline), 5))

print("Baseline Brier:",
      round(brier_score_loss(y_valid, baseline), 5))

# ============================================================
# 4. CALIBRATION TABLE
# ============================================================

calibration = pd.DataFrame({
    "Probability": probabilities,
    "Actual": y_valid.to_numpy()
})

calibration["Bin"] = pd.cut(
    calibration["Probability"],
    bins=np.linspace(0, 1, 11),
    include_lowest=True
)

calibration_table = (
    calibration.groupby(
        "Bin", observed=False
    )
    .agg(
        Mean_Predicted=("Probability", "mean"),
        Actual_Win_Rate=("Actual", "mean"),
        Fixtures=("Actual", "size")
    )
    .dropna()
    .reset_index()
)

calibration_table["Calibration_Error"] = (
    calibration_table["Actual_Win_Rate"]
    - calibration_table["Mean_Predicted"]
)

print("\nCALIBRATION TABLE")
print(
    calibration_table.round(4).to_string(index=False)
)

# Expected calibration error
ece = np.average(
    calibration_table["Calibration_Error"].abs(),
    weights=calibration_table["Fixtures"]
)

print("\nEXPECTED CALIBRATION ERROR")
print(round(ece, 5))

# ============================================================
# 5. CALIBRATION CURVE
# ============================================================

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    label="Perfect calibration"
)

plt.plot(
    calibration_table["Mean_Predicted"],
    calibration_table["Actual_Win_Rate"],
    marker="o",
    label="Seven-covariate GLM"
)

plt.xlabel("Mean predicted home-win probability")
plt.ylabel("Observed home-win frequency")
plt.title("NBA GLM Probability Calibration")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    DATA / "NBA_calibration_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 6. PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    probabilities[y_valid.to_numpy() == 1],
    bins=20,
    alpha=0.6,
    label="Home wins"
)

plt.hist(
    probabilities[y_valid.to_numpy() == 0],
    bins=20,
    alpha=0.6,
    label="Home losses"
)

plt.xlabel("Predicted home-win probability")
plt.ylabel("Number of fixtures")
plt.title("Predicted Probabilities by Actual Outcome")
plt.legend()

plt.savefig(
    DATA / "NBA_probability_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 7. CONFIDENCE AND PREDICTION ERRORS
# ============================================================

correct = predictions == y_valid.to_numpy()

confidence = np.maximum(
    probabilities,
    1 - probabilities
)

print("\nPREDICTION CONFIDENCE")

print(
    "Mean confidence (correct):",
    round(confidence[correct].mean(), 4)
)

print(
    "Mean confidence (incorrect):",
    round(confidence[~correct].mean(), 4)
)

print(
    "Predictions above 80% confidence:",
    int((confidence >= 0.8).sum())
)

# ============================================================
# 8. SAVE RESULTS
# ============================================================

calibration_table.to_csv(
    DATA / "NBA_calibration_table.csv",
    index=False
)

validation_predictions = valid[[
    "season",
    "game_date",
    "home_team",
    "away_team",
    "home_win"
]].copy()

validation_predictions["Predicted_Probability"] = (
    probabilities
)

validation_predictions["Predicted_Winner_Home"] = (
    predictions
)

validation_predictions.to_csv(
    DATA / "NBA_validation_predictions.csv",
    index=False
)

