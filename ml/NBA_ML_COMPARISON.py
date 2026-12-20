
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from xgboost import XGBClassifier


# ============================================================
# PART 1 — FILE PATHS AND MODEL SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "ml" / "comparison"

OUT.mkdir(parents=True, exist_ok=True)

COVARIATES = [
    "X1_season_points_diff",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X9_elo_diff",
    "X11_home_b2b",
    "X12_away_b2b"
]

TRAIN_SEASONS = [
    "2022-23",
    "2023-24",
    "2024-25"
]

TEST_SEASON = "2025-26"


# ============================================================
# PART 2 — LOAD DATA AND CREATE CHRONOLOGICAL SPLIT
# ============================================================

df = pd.read_csv(
    DATA / "NBA_covariates_complete.csv"
)

df["game_date"] = pd.to_datetime(df["game_date"])

required = [
    "season", "game_date",
    "home_team", "away_team", "home_win"
] + COVARIATES

missing_columns = sorted(
    set(required) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing CSV columns: {missing_columns}"
    )

selected_seasons = TRAIN_SEASONS + [TEST_SEASON]

subset = df[
    df["season"].isin(selected_seasons)
].copy()

keys = [
    "season", "game_date",
    "home_team", "away_team"
]

if subset.duplicated(keys).any():
    raise ValueError(
        "Duplicate games detected."
    )

if subset[COVARIATES + ["home_win"]].isna().any().any():
    raise ValueError(
        "Missing covariate or response values."
    )

if not subset["home_win"].isin([0, 1]).all():
    raise ValueError(
        "home_win must contain only 0 and 1."
    )

train = subset[
    subset["season"].isin(TRAIN_SEASONS)
].sort_values("game_date").copy()

test = subset[
    subset["season"] == TEST_SEASON
].sort_values("game_date").copy()

if train.empty or test.empty:
    raise ValueError(
        "Training or test dataset is empty."
    )

if train["game_date"].max() >= test["game_date"].min():
    raise ValueError(
        "Training overlaps the test period."
    )

X_train = train[COVARIATES]
y_train = train["home_win"].astype(int)

X_test = test[COVARIATES]
y_test = test["home_win"].astype(int)

print("\nFINAL MODEL COMPARISON — NBA 2025-26")
print("Training fixtures:", len(train))
print("Test fixtures:", len(test))
print("Number of covariates:", len(COVARIATES))


# ============================================================
# PART 3 — MODEL EVALUATION FUNCTION
# ============================================================

results = []

predictions = test[
    [
        "season", "game_date",
        "home_team", "away_team", "home_win"
    ]
].copy()


def evaluate_model(name, probabilities):

    p = np.asarray(
        probabilities, dtype=float
    ).reshape(-1)

    if len(p) != len(y_test) or not np.isfinite(p).all():
        raise ValueError(
            f"{name} returned invalid probabilities."
        )

    p = np.clip(p, 1e-15, 1 - 1e-15)

    predicted = (p >= 0.5).astype(int)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_test, predicted
        ),
        "ROC-AUC": roc_auc_score(
            y_test, p
        ),
        "Log Loss": log_loss(
            y_test, p, labels=[0, 1]
        ),
        "Brier Score": brier_score_loss(
            y_test, p
        )
    })

    predictions[
        f"{name}_home_win_probability"
    ] = p

    predictions[
        f"{name}_predicted_home_win"
    ] = predicted


# ============================================================
# PART 4 — BINOMIAL GLM
# ============================================================

X_train_glm = sm.add_constant(
    X_train, has_constant="add"
)

X_test_glm = sm.add_constant(
    X_test, has_constant="add"
)

glm = sm.GLM(
    y_train,
    X_train_glm,
    family=sm.families.Binomial()
).fit()

p_glm = glm.predict(X_test_glm)

evaluate_model("GLM", p_glm)


# ============================================================
# PART 5 — DECISION TREE
# ============================================================

decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_leaf=100,
    random_state=42
)

decision_tree.fit(X_train, y_train)

p_tree = decision_tree.predict_proba(
    X_test
)[:, 1]

evaluate_model("Decision Tree", p_tree)


# ============================================================
# PART 6 — RANDOM FOREST
# ============================================================

random_forest = RandomForestClassifier(
    n_estimators=300,
    criterion="gini",
    max_depth=5,
    min_samples_leaf=50,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_train, y_train)

p_rf = random_forest.predict_proba(
    X_test
)[:, 1]

evaluate_model("Random Forest", p_rf)


# ============================================================
# PART 7 — GRADIENT BOOSTING
# ============================================================

gradient_boosting = GradientBoostingClassifier(
    loss="log_loss",
    n_estimators=100,
    learning_rate=0.1,
    max_depth=1,
    min_samples_leaf=30,
    subsample=1.0,
    random_state=42
)

gradient_boosting.fit(X_train, y_train)

p_gb = gradient_boosting.predict_proba(
    X_test
)[:, 1]

evaluate_model("Gradient Boosting", p_gb)


# ============================================================
# PART 8 — XGBOOST
# ============================================================

xgboost = XGBClassifier(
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
    n_jobs=-1
)

xgboost.fit(X_train, y_train)

p_xgb = xgboost.predict_proba(
    X_test
)[:, 1]

evaluate_model("XGBoost", p_xgb)


# ============================================================
# PART 9 — COMPARE ALL FIVE MODELS
# ============================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "Log Loss"
).reset_index(drop=True)

print("\n2025-26 INDEPENDENT TEST RESULTS")

print(
    comparison.round(5).to_string(index=False)
)


# ============================================================
# PART 10 — HISTORICAL HOME-WIN BASELINE
# ============================================================

baseline_prob = float(y_train.mean())

baseline_p = np.full(
    len(y_test), baseline_prob
)

print("\nHISTORICAL HOME-WIN BASELINE")
print(
    "Constant probability:",
    round(baseline_prob, 5)
)
print(
    "Baseline log loss:",
    round(log_loss(y_test, baseline_p), 5)
)
print(
    "Baseline Brier score:",
    round(brier_score_loss(y_test, baseline_p), 5)
)


# ============================================================
# PART 11 — SAVE RESULTS
# ============================================================

comparison.to_csv(
    OUT / "NBA_2025_26_model_comparison.csv",
    index=False
)

predictions.to_csv(
    OUT / "NBA_2025_26_game_predictions.csv",
    index=False
)

print(
    "\nBEST MODEL BY TEST LOG LOSS:",
    comparison.loc[0, "Model"]
)

print("\nFILES SAVED TO:", OUT.resolve())

print("NBA_2025_26_model_comparison.csv")
print("NBA_2025_26_game_predictions.csv")


# ============================================================
# PART 12 — PERMUTATION COVARIATE IMPORTANCE
# ============================================================

importance_results = []

models = {
    "GLM": glm,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "Gradient Boosting": gradient_boosting,
    "XGBoost": xgboost
}

rng = np.random.default_rng(42)

for name, model in models.items():

    def probabilities(X):
        if name == "GLM":
            X_const = sm.add_constant(
                X, has_constant="add"
            )
            return np.asarray(model.predict(X_const))

        return model.predict_proba(X)[:, 1]

    original_loss = log_loss(
        y_test,
        probabilities(X_test),
        labels=[0, 1]
    )

    for covariate in COVARIATES:

        increases = []

        for repeat in range(5):

            X_shuffled = X_test.copy()

            X_shuffled[covariate] = rng.permutation(
                X_shuffled[covariate].to_numpy()
            )

            shuffled_loss = log_loss(
                y_test,
                probabilities(X_shuffled),
                labels=[0, 1]
            )

            increases.append(
                shuffled_loss - original_loss
            )

        importance_results.append({
            "Model": name,
            "Covariate": covariate,
            "Importance": np.mean(increases)
        })

importance = pd.DataFrame(importance_results)

print("\nCOVARIATE IMPORTANCE — TOP 5 PER MODEL")

for name in models:

    top = importance[
        importance["Model"] == name
    ].sort_values(
        "Importance", ascending=False
    ).head(5)

    print("\n", name)
    print(top.round(5).to_string(index=False))

importance.to_csv(
    OUT / "NBA_covariate_importance.csv",
    index=False
)


# ============================================================
# PART 13 — PROBABILITY CALIBRATION
# ============================================================

import matplotlib.pyplot as plt

calibration_results = []
calibration_bins = []

probability_columns = {
    "GLM": p_glm,
    "Decision Tree": p_tree,
    "Random Forest": p_rf,
    "Gradient Boosting": p_gb,
    "XGBoost": p_xgb
}

plt.figure(figsize=(8, 6))

for name, probabilities in probability_columns.items():

    p = np.asarray(probabilities)
    actual = y_test.to_numpy()

    bin_edges = np.linspace(0, 1, 11)

    bin_ids = np.minimum(
        np.digitize(p, bin_edges[1:-1]),
        9
    )

    ece = 0
    plot_x = []
    plot_y = []

    for b in range(10):

        mask = bin_ids == b
        count = mask.sum()

        if count == 0:
            continue

        mean_probability = p[mask].mean()
        observed_rate = actual[mask].mean()

        ece += (
            count / len(p)
        ) * abs(mean_probability - observed_rate)

        plot_x.append(mean_probability)
        plot_y.append(observed_rate)

        calibration_bins.append({
            "Model": name,
            "Bin": b + 1,
            "Count": count,
            "Mean Probability": mean_probability,
            "Observed Home Win Rate": observed_rate
        })

    calibration_results.append({
        "Model": name,
        "ECE": ece
    })

    plt.plot(
        plot_x,
        plot_y,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="black",
    label="Perfect calibration"
)

plt.xlabel("Mean predicted home-win probability")
plt.ylabel("Observed home-win frequency")
plt.title("NBA Model Calibration — 2025-26")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "NBA_model_calibration.png",
    dpi=300
)

plt.close()

calibration = pd.DataFrame(
    calibration_results
).sort_values("ECE")

print("\nMODEL CALIBRATION RESULTS")
print(calibration.round(5).to_string(index=False))

calibration.to_csv(
    OUT / "NBA_model_calibration.csv",
    index=False
)

pd.DataFrame(calibration_bins).to_csv(
    OUT / "NBA_model_calibration_bins.csv",
    index=False
)
