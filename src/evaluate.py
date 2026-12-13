from pathlib import Path
from time import perf_counter

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
FIGURES = REPORTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("AeroRUL - Independent Test Evaluation")
print("=" * 65)

# 1. Load independent test data

test = pd.read_csv(DATA / "test_features.csv")
labels = pd.read_csv(DATA / "test_rul_labels.csv")

with open(REPORTS / "feature_metadata.json") as f:
    feature_metadata = json.load(f)

with open(REPORTS / "best_model_metadata.json") as f:
    model_metadata = json.load(f)

features = feature_metadata["feature_columns"]
model_name = model_metadata["model_name"]

model = joblib.load(MODELS / "best_model.joblib")

# 2. Select final observed cycle of every engine

endpoints = (
    test.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
    .reset_index(drop=True)
)

evaluation = endpoints.merge(
    labels,
    on="engine_id",
    how="inner",
    validate="one_to_one"
)

assert len(evaluation) == 100
assert evaluation["engine_id"].nunique() == 100

X_test = evaluation[features]
y_test = evaluation["RUL"]

print("\n[1] INDEPENDENT TEST DATA")
print("Test engines:", len(evaluation))
print("Selected model:", model_name)
print("Predictive features:", len(features))

# 3. Generate predictions

start = perf_counter()

predicted = model.predict(X_test)

elapsed = perf_counter() - start

predicted = np.maximum(predicted, 0)

evaluation["Predicted_RUL"] = predicted
evaluation["Prediction_Error"] = predicted - y_test
evaluation["Absolute_Error"] = abs(
    evaluation["Prediction_Error"]
)

# 4. Calculate performance metrics

mae = mean_absolute_error(y_test, predicted)

rmse = np.sqrt(
    mean_squared_error(y_test, predicted)
)

r2 = r2_score(y_test, predicted)

error = predicted - y_test.to_numpy()

nasa_score = float(
    np.sum(
        np.where(
            error < 0,
            np.expm1(-error / 13),
            np.expm1(error / 10)
        )
    )
)

within_10 = float(
    np.mean(np.abs(error) <= 10) * 100
)

within_20 = float(
    np.mean(np.abs(error) <= 20) * 100
)

metrics = {
    "model": model_name,
    "test_engines": len(evaluation),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "NASA_Score": nasa_score,
    "Within_10_Cycles_Percent": within_10,
    "Within_20_Cycles_Percent": within_20,
    "Mean_Prediction_Error": float(np.mean(error)),
    "Overpredicted_Engines": int(np.sum(error > 0)),
    "Underpredicted_Engines": int(np.sum(error < 0)),
    "Inference_Time_ms": elapsed * 1000,
    "Inference_Per_Engine_ms":
        elapsed * 1000 / len(evaluation)
}

print("\n[2] INDEPENDENT TEST PERFORMANCE")

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# 5. Demonstration maintenance priority

def maintenance_priority(rul):
    if rul <= 20:
        return "Critical"
    elif rul <= 50:
        return "Warning"
    return "Normal"

evaluation["Maintenance_Priority"] = (
    evaluation["Predicted_RUL"]
    .apply(maintenance_priority)
)

# 6. Export results

output_columns = [
    "engine_id",
    "cycle",
    "RUL",
    "Predicted_RUL",
    "Prediction_Error",
    "Absolute_Error",
    "Maintenance_Priority"
]

evaluation[output_columns].to_csv(
    REPORTS / "test_predictions.csv",
    index=False
)

with open(REPORTS / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n[3] GENERATING EVALUATION CHARTS")

# Chart 1: Actual versus predicted

plt.figure(figsize=(9, 7))

plt.scatter(y_test, predicted, alpha=0.75)

limit = max(y_test.max(), predicted.max())

plt.plot(
    [0, limit],
    [0, limit],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual RUL (Cycles)")
plt.ylabel("Predicted RUL (Cycles)")
plt.title("Actual vs Predicted Remaining Useful Life")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "06_actual_vs_predicted.png",
    dpi=200
)

plt.close()

# Chart 2: Prediction error distribution

plt.figure(figsize=(10, 6))

sns.histplot(error, bins=20, kde=True)

plt.axvline(0, linestyle="--")
plt.title("RUL Prediction Error Distribution")
plt.xlabel("Predicted RUL - Actual RUL")
plt.ylabel("Number of Engines")
plt.tight_layout()

plt.savefig(
    FIGURES / "07_error_distribution.png",
    dpi=200
)

plt.close()

# Chart 3: Engine-wise predictions

ordered = evaluation.sort_values("RUL")

plt.figure(figsize=(14, 6))

plt.plot(
    range(len(ordered)),
    ordered["RUL"],
    label="Actual RUL"
)

plt.plot(
    range(len(ordered)),
    ordered["Predicted_RUL"],
    label="Predicted RUL",
    alpha=0.8
)

plt.title("Independent Engine RUL Predictions")
plt.xlabel("Test Engines Ordered by Actual RUL")
plt.ylabel("Remaining Useful Life")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "08_engine_predictions.png",
    dpi=200
)

plt.close()

# Chart 4: Maintenance priority distribution

plt.figure(figsize=(9, 6))

evaluation["Maintenance_Priority"].value_counts().plot(
    kind="bar"
)

plt.title("Predicted Maintenance Priority")
plt.xlabel("Priority Category")
plt.ylabel("Number of Engines")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES / "09_maintenance_priority.png",
    dpi=200
)

plt.close()

# 7. Summary

print("\n[4] MAINTENANCE PRIORITY SUMMARY")

print(
    evaluation["Maintenance_Priority"]
    .value_counts()
)

print("\n" + "=" * 65)
print("INDEPENDENT TEST EVALUATION COMPLETED")
print("=" * 65)