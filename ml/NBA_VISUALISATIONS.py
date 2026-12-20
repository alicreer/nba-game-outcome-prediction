from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# DAY 6 — NBA PROJECT VISUALISATIONS

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_DIR = ROOT / "results" / "ml" / "comparison"
HYBRID_DIR = ROOT / "results" / "ml" / "hybrid"
OUT = ROOT / "results" / "figures" / "day6"
OUT.mkdir(parents=True, exist_ok=True)


def load_csv(path, required_columns):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Check that the earlier analysis scripts have run."
        )
    data = pd.read_csv(path)
    missing = [c for c in required_columns if c not in data.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return data


# PART 1 — LOAD RESULTS
comparison = load_csv(
    COMPARISON_DIR / "NBA_2025_26_model_comparison.csv",
    ["Model", "Accuracy", "ROC-AUC", "Log Loss", "Brier Score"]
)
importance = load_csv(
    COMPARISON_DIR / "NBA_covariate_importance.csv",
    ["Model", "Covariate", "Importance"]
)
calibration = load_csv(
    COMPARISON_DIR / "NBA_model_calibration_bins.csv",
    ["Model", "Mean Probability", "Observed Home Win Rate"]
)

print("\\nDAY 6 — NBA PROJECT VISUALISATIONS")
print("Models loaded:", len(comparison))


# PART 2 — MODEL PERFORMANCE CHARTS
metrics = [
    ("Accuracy", "Higher is better"),
    ("ROC-AUC", "Higher is better"),
    ("Log Loss", "Lower is better"),
    ("Brier Score", "Lower is better")
]

for column, direction in metrics:
    ascending = column in ["Log Loss", "Brier Score"]
    chart_data = comparison.sort_values(column, ascending=ascending)

    plt.figure(figsize=(9, 5))
    plt.bar(chart_data["Model"], chart_data[column])
    plt.title(f"NBA Model Comparison — {column} ({direction})")
    plt.ylabel(column)
    plt.xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    filename = f"model_{column.lower().replace(' ', '_')}.png"
    plt.savefig(OUT / filename, dpi=300)
    plt.close()


# PART 3 — CALIBRATION CURVES
plt.figure(figsize=(8, 7))

for model_name in comparison["Model"]:
    model_data = calibration[
        calibration["Model"] == model_name
    ].sort_values("Mean Probability")

    if not model_data.empty:
        plt.plot(
            model_data["Mean Probability"],
            model_data["Observed Home Win Rate"],
            marker="o",
            label=model_name
        )

plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.title("NBA Model Calibration — 2025–26")
plt.xlabel("Mean predicted home-win probability")
plt.ylabel("Observed home-win frequency")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT / "model_calibration.png", dpi=300)
plt.close()


# PART 4 — COVARIATE IMPORTANCE
for model_name in importance["Model"].drop_duplicates():
    model_data = importance[
        importance["Model"] == model_name
    ].sort_values("Importance", ascending=True)

    plt.figure(figsize=(9, 6))
    plt.barh(model_data["Covariate"], model_data["Importance"])
    plt.title(f"Permutation Covariate Importance — {model_name}")
    plt.xlabel("Increase in log loss after shuffling")
    plt.ylabel("Covariate")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_").replace("-", "_")
    plt.savefig(OUT / f"importance_{safe_name}.png", dpi=300)
    plt.close()


# PART 5 — HYBRID WEIGHTING CHART (OPTIONAL)
hybrid_path = HYBRID_DIR / "NBA_hybrid_validation_weights.csv"

if hybrid_path.exists():
    hybrid = pd.read_csv(hybrid_path)
    if {"GLM Weight", "Log Loss"}.issubset(hybrid.columns):
        hybrid = hybrid.sort_values("GLM Weight")
        plt.figure(figsize=(8, 5))
        plt.plot(hybrid["GLM Weight"], hybrid["Log Loss"], marker="o")
        plt.title("GLM–XGBoost Hybrid — Validation Log Loss")
        plt.xlabel("GLM weight")
        plt.ylabel("Validation log loss")
        plt.tight_layout()
        plt.savefig(OUT / "hybrid_weighting_log_loss.png", dpi=300)
        plt.close()
else:
    print("Hybrid weighting file not found; skipping optional hybrid chart.")


# PART 6 — SUMMARY
print("\\nVISUALISATIONS CREATED")
for path in sorted(OUT.glob("*.png")):
    print(path.name)

print("\\nSaved to:", OUT.resolve())
