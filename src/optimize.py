from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

print("=" * 65)
print("AeroRUL - Model Optimization")
print("=" * 65)

# Load development data only

train = pd.read_csv(DATA / "train_features.csv")
val = pd.read_csv(DATA / "validation_features.csv")

df = pd.concat([train, val], ignore_index=True)

with open(REPORTS / "feature_metadata.json") as f:
    metadata = json.load(f)

all_features = metadata["feature_columns"]

sensor_features = [
    c for c in all_features if c != "cycle"
]

experiments = {
    "A_Original": {
        "features": all_features,
        "cap": None,
        "weighted": False
    },
    "B_Without_Cycle": {
        "features": sensor_features,
        "cap": None,
        "weighted": False
    },
    "C_Capped_RUL": {
        "features": all_features,
        "cap": 125,
        "weighted": False
    },
    "D_Sensor_Only_Capped": {
        "features": sensor_features,
        "cap": 125,
        "weighted": False
    },
    "E_Low_RUL_Weighted": {
        "features": all_features,
        "cap": None,
        "weighted": True
    }
}


def nasa_score(actual, predicted):

    error = np.asarray(predicted) - np.asarray(actual)

    return float(np.sum(np.where(
        error < 0,
        np.expm1(-error / 13),
        np.expm1(error / 10)
    )))


def create_model():

    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=42
    )


def select_endpoints(data):

    rows = []

    for engine_id, group in data.groupby("engine_id"):

        group = group.sort_values("cycle")

        rng = np.random.default_rng(
            42 + int(engine_id)
        )

        position = rng.integers(
            int(len(group) * 0.30),
            int(len(group) * 0.90) + 1
        )

        rows.append(group.iloc[position])

    return pd.DataFrame(rows)


# Five-fold engine-wise cross-validation

cv = GroupKFold(n_splits=5)

splits = list(cv.split(
    df,
    groups=df["engine_id"]
))

results = []
fold_results = []

for name, config in experiments.items():

    print(f"\nExperiment: {name}", flush=True)

    features = config["features"]

    actual_values = []
    predicted_values = []

    total_time = 0

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        development = df.iloc[train_idx]
        validation = df.iloc[val_idx]

        endpoints = select_endpoints(validation)

        X_train = development[features]
        y_train = development["RUL"].copy()

        if config["cap"] is not None:
            y_train = y_train.clip(
                upper=config["cap"]
            )

        weights = None

        if config["weighted"]:
            weights = np.where(
                development["RUL"] <= 50,
                2.0,
                1.0
            )

        model = create_model()

        start = perf_counter()

        model.fit(
            X_train,
            y_train,
            sample_weight=weights
        )

        total_time += perf_counter() - start

        actual = endpoints["RUL"].to_numpy()

        predicted = np.maximum(
            model.predict(endpoints[features]),
            0
        )

        actual_values.extend(actual)
        predicted_values.extend(predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        fold_results.append({
            "Experiment": name,
            "Fold": fold,
            "RMSE": rmse,
            "MAE": mean_absolute_error(
                actual, predicted
            ),
            "NASA_Score": nasa_score(
                actual, predicted
            )
        })

        print(
            f"  Fold {fold}/5 | RMSE: {rmse:.2f}",
            flush=True
        )

    actual = np.array(actual_values)
    predicted = np.array(predicted_values)

    error = predicted - actual

    results.append({
        "Experiment": name,
        "Features": len(features),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "NASA_Score": nasa_score(
            actual, predicted
        ),
        "Bias": float(error.mean()),
        "Overprediction_Percent":
            float((error > 0).mean() * 100),
        "Max_Overprediction":
            float(error.max()),
        "Training_Time_s": total_time
    })


# Compare experimental results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "NASA_Score"
).reset_index(drop=True)

results_df.to_csv(
    REPORTS / "optimization_results.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    REPORTS / "optimization_folds.csv",
    index=False
)

print("\n" + "=" * 65)
print("OPTIMIZATION RESULTS")
print("=" * 65)

print(results_df.round(3).to_string(index=False))


# Select candidate using asymmetric penalty

best_name = results_df.iloc[0]["Experiment"]

config = experiments[best_name]

features = config["features"]

y = df["RUL"].copy()

if config["cap"] is not None:
    y = y.clip(upper=config["cap"])

weights = None

if config["weighted"]:
    weights = np.where(
        df["RUL"] <= 50,
        2.0,
        1.0
    )

candidate = create_model()

candidate.fit(
    df[features],
    y,
    sample_weight=weights
)

joblib.dump(
    candidate,
    MODELS / "optimized_candidate.joblib"
)

candidate_metadata = {
    "experiment": best_name,
    "features": features,
    "rul_cap": config["cap"],
    "weighted": config["weighted"],
    "selection_metric": "NASA_Score",
    "validation_method": "5-fold GroupKFold",
    "development_engines": 100,
    "independent_test_status": "Not evaluated"
}

with open(
    REPORTS / "optimized_metadata.json",
    "w"
) as f:
    json.dump(candidate_metadata, f, indent=4)

print("\nSelected candidate:", best_name)

print("Original model preserved.")

print("\nOPTIMIZATION COMPLETED SUCCESSFULLY")