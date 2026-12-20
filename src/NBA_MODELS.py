# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 2. LOAD COVARIATE MATRIX
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "NBA_covariates_complete.csv"
nba = pd.read_csv(DATA_PATH)
nba["game_date"] = pd.to_datetime(nba["game_date"])
nba = nba.sort_values(["game_date", "home_team", "away_team"]).reset_index(drop=True)

print("Total fixtures:", len(nba))
print("Total columns:", len(nba.columns))

# ============================================================
# 3. DEFINE COVARIATES AND RESPONSE
# ============================================================

covariates = [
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
    "X12_away_b2b"]
response = "home_win"

# Check required columns
required = covariates + [response, "season", "game_date"]
missing_columns = [col for col in required if col not in nba.columns]
if missing_columns:raise ValueError(f"Missing columns: {missing_columns}")

# Check for missing or infinite covariate values
if nba[covariates].isna().any().any():raise ValueError("Missing covariate values detected")
if not np.isfinite(nba[covariates].to_numpy(dtype=float)).all():raise ValueError("Infinite covariate values detected")
if not nba[response].isin([0, 1]).all():raise ValueError("Response must contain only 0 and 1")

# ============================================================
# 4. CHRONOLOGICAL DATA SPLIT
# ============================================================

# Seasons used for training
training_seasons = [
    "2022-23",
    "2023-24",
    "2024-25"]

# Season used for validation
validation_seasons = ["2025-26"]

# Season reserved for final testing
test_seasons = ["2026-27"]

# Split the complete dataset
train = nba[nba["season"].isin(training_seasons)].copy()
valid = nba[nba["season"].isin(validation_seasons)].copy()
test = nba[nba["season"].isin(test_seasons)].copy()

# Check chronological ordering / no fixtures lost
assert train["game_date"].max() < valid["game_date"].min()
assert valid["game_date"].max() < test["game_date"].min()
assert len(train) + len(valid) + len(test) == len(nba)

# Display results
print("\nCHRONOLOGICAL DATA SPLIT")
print("Training fixtures:", len(train))
print("Validation fixtures:", len(valid))
print("Test fixtures:", len(test))

# ============================================================
# 5. CONSTRUCT COVARIATE MATRICES AND RESPONSE VECTORS
# ============================================================

# Training data
X_train = train[covariates].copy()
y_train = train["home_win"].copy()

# Validation data
X_valid = valid[covariates].copy()
y_valid = valid["home_win"].copy()

# Final unseen test data
X_test = test[covariates].copy()

# Display results
print("\nCOVARIATE MATRIX DIMENSIONS")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_valid:", X_valid.shape)
print("y_valid:", y_valid.shape)
print("X_test:", X_test.shape)

# ============================================================
# 6. FULL 12-COVARIATE BINOMIAL GLM
# ============================================================

import statsmodels.api as sm

# Add the intercept to our training covariate matrix
X_train_glm = sm.add_constant(
    X_train,
    has_constant="add")

# Specify the binomial GLM with a logit link
glm_model = sm.GLM(y_train,X_train_glm,
    family=sm.families.Binomial(link=sm.families.links.Logit()))

# Fit the model using maximum likelihood
glm_results = glm_model.fit()

# Display the full model summary
print("\nFULL 12-COVARIATE BINOMIAL GLM")
print(glm_results.summary())

# Create a table of estimated coefficients / results
coefficient_table = pd.DataFrame({
    "Coefficient": glm_results.params,
    "Std Error": glm_results.bse,
    "Z-statistic": glm_results.tvalues,
    "P-value": glm_results.pvalues})
coefficient_table["Significant 5%"] = (coefficient_table["P-value"] < 0.05)
print("\nGLM COEFFICIENT TABLE")
print(coefficient_table.round(5).to_string())
