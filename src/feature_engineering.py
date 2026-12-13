from pathlib import Path
import pandas as pd
import json
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

print("=" * 60)
print("AeroRUL - Feature Engineering")
print("=" * 60)

train = pd.read_csv(DATA / "train_processed.csv")
test = pd.read_csv(DATA / "test_processed.csv")

# 1. Engine-wise splitting

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(train, groups=train["engine_id"])
)

development = train.iloc[train_idx].copy()
validation = train.iloc[val_idx].copy()

assert set(development["engine_id"]).isdisjoint(
    validation["engine_id"]
)

print("\n[1] ENGINE-WISE SPLIT")

print("Training engines:",
      development["engine_id"].nunique())

print("Validation engines:",
      validation["engine_id"].nunique())

print("Engine overlap: 0")

# 2. Select non-constant sensors using training partition

sensors = [
    c for c in development.columns
    if c.startswith("sensor_")
    and development[c].nunique() > 1
]

print("\n[2] SENSOR SELECTION")
print("Selected sensors:", len(sensors))
print(sensors)


# 3. Time-series feature generation

def generate_features(df):

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    features = {}

    for sensor in sensors:

        grouped = df.groupby("engine_id")[sensor]

        for window in [5, 10]:

            features[f"{sensor}_mean_{window}"] = (
                grouped.transform(
                    lambda x: x.rolling(
                        window, min_periods=1
                    ).mean()
                )
            )

            features[f"{sensor}_std_{window}"] = (
                grouped.transform(
                    lambda x: x.rolling(
                        window, min_periods=1
                    ).std(ddof=0)
                )
            )

        features[f"{sensor}_lag_1"] = (
            grouped.shift(1).fillna(df[sensor])
        )

        features[f"{sensor}_change"] = (
            grouped.diff().fillna(0)
        )

    base_columns = ["engine_id", "cycle"] + sensors

    if "RUL" in df.columns:
        base_columns.append("RUL")

    result = pd.concat(
        [
            df[base_columns],
            pd.DataFrame(features)
        ],
        axis=1
    )

    return result


print("\n[3] GENERATING TIME-SERIES FEATURES")

train_features = generate_features(development)
val_features = generate_features(validation)
test_features = generate_features(test)

# 4. Feature validation

feature_columns = [
    c for c in train_features.columns
    if c not in ["engine_id", "RUL"]
]

assert not train_features.isna().any().any()
assert not val_features.isna().any().any()
assert not test_features.isna().any().any()

assert all(c in test_features.columns
           for c in feature_columns)

print("\n[4] FEATURE VALIDATION")

print("Training shape:", train_features.shape)
print("Validation shape:", val_features.shape)
print("Testing shape:", test_features.shape)
print("Predictive features:", len(feature_columns))
print("Missing values: 0")

# 5. Export engineered datasets

train_features.to_csv(
    DATA / "train_features.csv", index=False
)

val_features.to_csv(
    DATA / "validation_features.csv", index=False
)

test_features.to_csv(
    DATA / "test_features.csv", index=False
)

metadata = {
    "selected_sensors": sensors,
    "feature_columns": feature_columns,
    "feature_count": len(feature_columns),
    "rolling_windows": [5, 10],
    "training_engines": 80,
    "validation_engines": 20,
    "random_state": 42
}

with open(REPORTS / "feature_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)