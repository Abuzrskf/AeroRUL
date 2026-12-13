from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("AeroRUL - Model Explainability and Error Analysis")
print("=" * 65)

# 1. Load model and data

model = joblib.load(MODELS / "best_model.joblib")

validation = pd.read_csv(
    DATA / "validation_features.csv"
)

predictions = pd.read_csv(
    REPORTS / "test_predictions.csv"
)

with open(REPORTS / "feature_metadata.json") as f:
    metadata = json.load(f)

features = metadata["feature_columns"]

X_val = validation[features]
y_val = validation["RUL"]

# 2. Permutation feature importance

print("\n[1] CALCULATING FEATURE IMPORTANCE")

importance = permutation_importance(
    model,
    X_val,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
}).sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    REPORTS / "feature_importance.csv",
    index=False
)

print(importance_df.head(10).to_string(index=False))

top_features = importance_df.head(15)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Predictive Features")
plt.xlabel("Increase in MAE After Feature Permutation")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    FIGURES / "10_feature_importance.png",
    dpi=200
)

plt.close()

# 3. Error analysis by engine

print("\n[2] WORST PREDICTIONS")

worst = predictions.nlargest(
    10,
    "Absolute_Error"
)

print(worst[
    [
        "engine_id",
        "RUL",
        "Predicted_RUL",
        "Prediction_Error"
    ]
].round(2).to_string(index=False))

worst.to_csv(
    REPORTS / "worst_predictions.csv",
    index=False
)

# 4. NASA penalty contribution

error = predictions["Prediction_Error"]

predictions["NASA_Penalty"] = np.where(
    error < 0,
    np.expm1(-error / 13),
    np.expm1(error / 10)
)

penalty_ranking = predictions.sort_values(
    "NASA_Penalty",
    ascending=False
)

penalty_ranking.to_csv(
    REPORTS / "nasa_penalty_analysis.csv",
    index=False
)

print("\n[3] LARGEST NASA PENALTIES")

print(penalty_ranking[
    [
        "engine_id",
        "RUL",
        "Predicted_RUL",
        "NASA_Penalty"
    ]
].head(5).round(2).to_string(index=False))

# 5. Performance across degradation stages

predictions["Actual_RUL_Stage"] = pd.cut(
    predictions["RUL"],
    bins=[-1, 20, 50, 100, np.inf],
    labels=[
        "0-20 cycles",
        "21-50 cycles",
        "51-100 cycles",
        "100+ cycles"
    ]
)

stage_analysis = predictions.groupby(
    "Actual_RUL_Stage",
    observed=True
).agg(
    Engines=("engine_id", "count"),
    MAE=("Absolute_Error", "mean"),
    Bias=("Prediction_Error", "mean"),
    NASA_Score=("NASA_Penalty", "sum")
)

stage_analysis.to_csv(
    REPORTS / "degradation_stage_analysis.csv"
)

print("\n[4] DEGRADATION STAGE ANALYSIS")

print(stage_analysis.round(2))

plt.figure(figsize=(10, 6))

stage_analysis["MAE"].plot(kind="bar")

plt.title("Prediction Error by Actual RUL Stage")
plt.xlabel("Remaining Useful Life Stage")
plt.ylabel("Mean Absolute Error (Cycles)")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    FIGURES / "11_stage_error_analysis.png",
    dpi=200
)

plt.close()

# 6. Prediction bias visualization

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=predictions,
    x="RUL",
    y="Prediction_Error"
)

plt.axhline(0, linestyle="--")

plt.title("Prediction Bias Across Engine Life")
plt.xlabel("Actual Remaining Useful Life")
plt.ylabel("Predicted RUL - Actual RUL")

plt.tight_layout()

plt.savefig(
    FIGURES / "12_prediction_bias.png",
    dpi=200
)

plt.close()

# 7. Error summary

summary = {
    "mean_bias": float(error.mean()),
    "maximum_overprediction": float(error.max()),
    "maximum_underprediction": float(error.min()),
    "overprediction_percent": float(
        (error > 0).mean() * 100
    ),
    "top_predictive_feature":
        str(importance_df.iloc[0]["Feature"]),
    "top_5_penalty_contribution_percent": float(
        penalty_ranking.head(5)["NASA_Penalty"].sum()
        / predictions["NASA_Penalty"].sum() * 100
    )
}

with open(
    REPORTS / "explainability_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\n[5] EXPLAINABILITY SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\n" + "=" * 65)
print("EXPLAINABILITY COMPLETED SUCCESSFULLY")
print("=" * 65)