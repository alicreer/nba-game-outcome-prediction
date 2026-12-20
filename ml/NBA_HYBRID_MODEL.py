
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss
from xgboost import XGBClassifier


# ============================================================
# PART 1 - PATHS, COVARIATES AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "NBA_covariates_complete.csv"
OUT = ROOT / "results" / "ml" / "hybrid"
OUT.mkdir(parents=True, exist_ok=True)

COVARIATES = [
    "X1_season_points_diff",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X9_elo_diff",
    "X11_home_b2b",
    "X12_away_b2b",
]

INITIAL_TRAIN_SEASONS = ["2022-23", "2023-24"]
VALIDATION_SEASON = "2024-25"
FINAL_TRAIN_SEASONS = INITIAL_TRAIN_SEASONS + [VALIDATION_SEASON]
TEST_SEASON = "2025-26"

# Alpha = proportion of the GLM probability in the hybrid prediction.
# 0.00 = pure XGBoost; 1.00 = pure GLM.
WEIGHTS = np.round(np.linspace(0.0, 1.0, 21), 2)
THRESHOLDS = np.round(np.arange(0.40, 0.601, 0.01), 2)


# ============================================================
# PART 2 - LOAD AND CHECK THE DATA
# ============================================================

df = pd.read_csv(DATA)
df["game_date"] = pd.to_datetime(df["game_date"])

required = ["season", "game_date", "home_team", "away_team", "home_win"] + COVARIATES
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

used = df.loc[df["season"].isin(FINAL_TRAIN_SEASONS + [TEST_SEASON])].copy()
if used[COVARIATES + ["home_win"]].isna().any().any():
    raise ValueError("Missing covariate or response values")
if not used["home_win"].isin([0, 1]).all():
    raise ValueError("home_win must contain only zero or one")
if used.duplicated(["season", "game_date", "home_team", "away_team"]).any():
    raise ValueError("Duplicate fixtures found")


def get_seasons(seasons):
    part = used.loc[used["season"].isin(seasons)].sort_values("game_date").copy()
    if part.empty:
        raise ValueError(f"No fixtures for {seasons}")
    return part


initial_train = get_seasons(INITIAL_TRAIN_SEASONS)
validation = get_seasons([VALIDATION_SEASON])
final_train = get_seasons(FINAL_TRAIN_SEASONS)
test = get_seasons([TEST_SEASON])

if not (initial_train.game_date.max() < validation.game_date.min()
        and final_train.game_date.max() < test.game_date.min()):
    raise ValueError("Chronological split is not valid")

print("\nNBA HYBRID — GLM + XGBOOST")
print(f"Initial train: {len(initial_train)} games")
print(f"Validation ({VALIDATION_SEASON}): {len(validation)} games")
print(f"Final train: {len(final_train)} games")
print(f"Exploratory test ({TEST_SEASON}): {len(test)} games")


# ============================================================
# PART 3 - TRAIN THE SAME GLM AND XGBOOST AS DAY 5
# ============================================================


def fit_predict_models(training, future):
    x_train = training[COVARIATES]
    y_train = training["home_win"].astype(int)
    x_future = future[COVARIATES]

    glm = sm.GLM(
        y_train,
        sm.add_constant(x_train, has_constant="add"),
        family=sm.families.Binomial(),
    ).fit()
    p_glm = np.asarray(
        glm.predict(sm.add_constant(x_future, has_constant="add")),
        dtype=float,
    )

    # Selected earlier using 2024-25 validation; not tuned on 2025-26.
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=100,
        learning_rate=0.1,
        max_depth=1,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=15,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(x_train, y_train)
    p_xgb = np.asarray(xgb.predict_proba(x_future)[:, 1], dtype=float)

    return p_glm, p_xgb


def blend(p_glm, p_xgb, glm_weight):
    return glm_weight * p_glm + (1.0 - glm_weight) * p_xgb


def expected_calibration_error(y, p, bins=10):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    groups = np.minimum(np.floor(p * bins).astype(int), bins - 1)
    error = 0.0
    for group in range(bins):
        mask = groups == group
        if mask.any():
            error += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return error


def metrics(y, p, threshold=0.5):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predicted probability")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Predicted probabilities outside [0, 1]")
    p_safe = np.clip(p, 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=int)
    return {
        "Accuracy": accuracy_score(y, (p >= threshold).astype(int)),
        "ROC-AUC": roc_auc_score(y, p),
        "Log Loss": log_loss(y, p_safe, labels=[0, 1]),
        "Brier": brier_score_loss(y, p),
        "ECE": expected_calibration_error(y, p),
    }


# ============================================================
# PART 4 - CHOOSE A BLEND WEIGHT USING 2024-25 VALIDATION
# ============================================================

p_glm_val, p_xgb_val = fit_predict_models(initial_train, validation)
y_val = validation["home_win"].astype(int).to_numpy()

weight_rows = []
for alpha in WEIGHTS:
    p = blend(p_glm_val, p_xgb_val, alpha)
    weight_rows.append({"GLM Weight": float(alpha),
                        "XGBoost Weight": float(1 - alpha),
                        **metrics(y_val, p)})

weight_table = pd.DataFrame(weight_rows).sort_values(
    ["Log Loss", "GLM Weight"], ascending=[True, False]
).reset_index(drop=True)
weight_table.to_csv(OUT / "NBA_hybrid_validation_weights.csv", index=False)

best_alpha = float(weight_table.loc[0, "GLM Weight"])
print("\n2024-25 VALIDATION — TOP 10 WEIGHTINGS (LOWEST LOG LOSS)")
print(weight_table.head(10).round(5).to_string(index=False))
print(f"\nSELECTED BLEND: {best_alpha:.0%} GLM + {1-best_alpha:.0%} XGBoost")


# ============================================================
# PART 5 - TEST CLASSIFICATION THRESHOLDS USING VALIDATION
# ============================================================

threshold_rows = []
for threshold in THRESHOLDS:
    result = metrics(y_val, p_glm_val, threshold=float(threshold))
    threshold_rows.append({"GLM Threshold": float(threshold), **result})

threshold_table = pd.DataFrame(threshold_rows).sort_values(
    ["Accuracy", "GLM Threshold"], ascending=[False, True]
).reset_index(drop=True)
threshold_table.to_csv(OUT / "NBA_GLM_validation_thresholds.csv", index=False)

# Tie-break: choose a threshold closest to the conventional 0.50.
best_acc = threshold_table["Accuracy"].max()
ties = threshold_table.loc[
    np.isclose(threshold_table["Accuracy"], best_acc)
].copy()
ties["Distance to 0.5"] = (ties["GLM Threshold"] - 0.5).abs()
best_threshold = float(ties.sort_values(
    ["Distance to 0.5", "GLM Threshold"]
).iloc[0]["GLM Threshold"])

print("\n2024-25 VALIDATION — TOP 10 GLM THRESHOLDS (HIGHEST ACCURACY)")
print(threshold_table.head(10).round(5).to_string(index=False))
print(f"\nSELECTED GLM CLASSIFICATION THRESHOLD: {best_threshold:.2f}")
print("Threshold changes classifications, NOT probability log loss or calibration.")


# ============================================================
# PART 6 - REFIT ON 3 SEASONS AND EVALUATE ON 2025-26
# ============================================================

p_glm_test, p_xgb_test = fit_predict_models(final_train, test)
p_hybrid_test = blend(p_glm_test, p_xgb_test, best_alpha)
y_test = test["home_win"].astype(int).to_numpy()

model_rows = []
for name, probabilities, threshold in [
    ("GLM (threshold 0.50)", p_glm_test, 0.5),
    ("XGBoost (threshold 0.50)", p_xgb_test, 0.5),
    (f"Hybrid ({best_alpha:.0%} GLM)", p_hybrid_test, 0.5),
    (f"GLM (threshold {best_threshold:.2f})", p_glm_test, best_threshold),
]:
    model_rows.append({"Model": name, "Threshold": threshold,
                       **metrics(y_test, probabilities, threshold)})

comparison = pd.DataFrame(model_rows)
print("\n2025-26 EXPLORATORY COMPARISON — NO TUNING ON THIS SEASON")
print(comparison.round(5).to_string(index=False))
comparison.to_csv(OUT / "NBA_hybrid_2025_26_comparison.csv", index=False)

predictions = test[["season", "game_date", "home_team", "away_team", "home_win"]].copy()
predictions["GLM_probability"] = p_glm_test
predictions["XGBoost_probability"] = p_xgb_test
predictions["Hybrid_probability"] = p_hybrid_test
predictions["GLM_predicted_home_win"] = (p_glm_test >= 0.5).astype(int)
predictions["XGBoost_predicted_home_win"] = (p_xgb_test >= 0.5).astype(int)
predictions["Hybrid_predicted_home_win"] = (p_hybrid_test >= 0.5).astype(int)
predictions["GLM_tuned_threshold_predicted_home_win"] = (
    p_glm_test >= best_threshold
).astype(int)
predictions.to_csv(OUT / "NBA_hybrid_2025_26_predictions.csv", index=False)

print("\nFILES SAVED TO:", OUT.resolve())
print("- NBA_hybrid_validation_weights.csv")
print("- NBA_GLM_validation_thresholds.csv")
print("- NBA_hybrid_2025_26_comparison.csv")
print("- NBA_hybrid_2025_26_predictions.csv")
print("\nNote: A genuinely independent assessment of a new hybrid needs later results.")
