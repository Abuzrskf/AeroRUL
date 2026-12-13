from pathlib import Path
from time import perf_counter

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("AeroRUL - Machine Learning Engine")
print("=" * 65)

# 1. Load engineered datasets

train = pd.read_csv(DATA / "train_features.csv")
val = pd.read_csv(DATA / "validation_features.csv")

with open(REPORTS / "feature_metadata.json") as f:
    metadata = json.load(f)

features = metadata["feature_columns"]

X_train = train[features]
y_train = train["RUL"]

# Use one simulated observation endpoint
# per validation engine.

rng = np.random.default_rng(42)

validation_rows = []

for engine_id, group in val.groupby("engine_id"):

    group = group.sort_values("cycle")

    minimum = int(len(group) * 0.30)
    maximum = int(len(group) * 0.90)

    position = rng.integers(minimum, maximum + 1)

    validation_rows.append(group.iloc[position])

val_endpoints = pd.DataFrame(validation_rows)

X_val = val_endpoints[features]
y_val = val_endpoints["RUL"]

print("\n[1] DATASET SUMMARY")

print("Training samples:", len(X_train))
print("Validation endpoints:", len(X_val))
print("Predictive features:", len(features))


# 2. NASA asymmetric scoring function

def nasa_score(actual, predicted):

    error = np.asarray(predicted) - np.asarray(actual)

    penalties = np.where(
        error < 0,
        np.expm1(-error / 13),
        np.expm1(error / 10)
    )

    return float(np.sum(penalties))


# 3. Define models

models = {
    "Dummy_Baseline": DummyRegressor(
        strategy="mean"
    ),

    "Linear_Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "Random_Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient_Boosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42
    )
}

results = []
trained_models = {}

predictions = val_endpoints[
    ["engine_id", "cycle", "RUL"]
].copy()

print("\n[2] MODEL TRAINING")

for name, model in models.items():

    print("\nTraining:", name, flush=True)

    start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start

    start = perf_counter()

    predicted = model.predict(X_val)

    inference_time = perf_counter() - start

    predicted = np.maximum(predicted, 0)

    mae = mean_absolute_error(y_val, predicted)

    rmse = np.sqrt(
        mean_squared_error(y_val, predicted)
    )

    r2 = r2_score(y_val, predicted)

    score = nasa_score(y_val, predicted)

    results.append({
        "Model": name,
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "NASA_Score": score,
        "Training_Time_s": training_time,
        "Inference_Time_ms": inference_time * 1000,
        "Inference_Per_Engine_ms":
            inference_time * 1000 / len(X_val)
    })

    predictions[name] = predicted

    trained_models[name] = model

    joblib.dump(
        model,
        MODELS / f"{name}.joblib"
    )

    print(f"MAE: {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"R2: {r2:.4f}")
    print(f"NASA Score: {score:.2f}")
    print(f"Training time: {training_time:.2f}s")


# 4. Compare models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n[3] MODEL COMPARISON")

print(results_df.round(4).to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODELS / "best_model.joblib"
)

results_df.to_csv(
    REPORTS / "model_comparison.csv",
    index=False
)

predictions.to_csv(
    REPORTS / "validation_predictions.csv",
    index=False
)

# 5. Save best model metadata

best_metadata = {
    "model_name": best_model_name,
    "selection_metric": "RMSE",
    "feature_count": len(features),
    "validation_engines": len(X_val),
    "validation_protocol": "one endpoint per engine",
    "validation_seed": 42,
    "MAE": float(results_df.iloc[0]["MAE"]),
    "RMSE": float(results_df.iloc[0]["RMSE"]),
    "R2": float(results_df.iloc[0]["R2"]),
    "NASA_Score": float(
        results_df.iloc[0]["NASA_Score"]
    )
}

with open(REPORTS / "best_model_metadata.json", "w") as f:
    json.dump(best_metadata, f, indent=4)

print("\n[4] BEST MODEL")

print("Selected model:", best_model_name)

print("=" * 65)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)