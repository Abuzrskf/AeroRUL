from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train = pd.read_csv(
    RAW / "train_FD001.txt",
    sep=r"\s+", header=None, names=columns
)

test = pd.read_csv(
    RAW / "test_FD001.txt",
    sep=r"\s+", header=None, names=columns
)

rul_labels = pd.read_csv(
    RAW / "RUL_FD001.txt",
    sep=r"\s+", header=None, names=["RUL"]
)

print("=" * 60)
print("AeroRUL - Data Preprocessing Engine")
print("=" * 60)

# Data quality checks
print("\n[1] DATA QUALITY")

print("Training missing values:", train.isna().sum().sum())
print("Testing missing values:", test.isna().sum().sum())
print("Training duplicate rows:", train.duplicated().sum())
print("Testing duplicate rows:", test.duplicated().sum())

assert not train.isna().any().any()
assert not test.isna().any().any()
assert not train.duplicated(["engine_id", "cycle"]).any()
assert not test.duplicated(["engine_id", "cycle"]).any()

train = train.sort_values(
    ["engine_id", "cycle"]
).reset_index(drop=True)

test = test.sort_values(
    ["engine_id", "cycle"]
).reset_index(drop=True)

# Calculate training RUL
print("\n[2] REMAINING USEFUL LIFE")

train["RUL"] = (
    train.groupby("engine_id")["cycle"].transform("max")
    - train["cycle"]
)

print("Minimum RUL:", train["RUL"].min())
print("Maximum RUL:", train["RUL"].max())
print("Average RUL:", round(train["RUL"].mean(), 2))

# Engine lifespan analysis
print("\n[3] ENGINE LIFESPAN ANALYSIS")

lifespan = train.groupby("engine_id")["cycle"].max()

print("Shortest lifespan:", lifespan.min())
print("Longest lifespan:", lifespan.max())
print("Average lifespan:", round(lifespan.mean(), 2))

# Identify constant measurements
print("\n[4] SENSOR QUALITY ANALYSIS")

measurement_columns = [
    c for c in columns
    if c.startswith(("sensor_", "setting_"))
]

constant_columns = [
    c for c in measurement_columns
    if train[c].nunique() <= 1
]

print("Constant measurements:", constant_columns)

sensor_summary = train[measurement_columns].agg(
    ["min", "max", "mean", "std", "nunique"]
).T

sensor_summary.to_csv(
    REPORTS / "sensor_quality.csv"
)

# Save processed datasets
print("\n[5] EXPORTING PROCESSED DATA")

train.to_csv(
    PROCESSED / "train_processed.csv",
    index=False
)

test.to_csv(
    PROCESSED / "test_processed.csv",
    index=False
)

engine_ids = sorted(test["engine_id"].unique())

assert len(engine_ids) == len(rul_labels)

rul_labels.insert(0, "engine_id", engine_ids)

rul_labels.to_csv(
    PROCESSED / "test_rul_labels.csv",
    index=False
)

lifespan.rename("lifespan").to_csv(
    REPORTS / "engine_lifespan.csv"
)

metadata = {
    "training_rows": len(train),
    "testing_rows": len(test),
    "training_engines": int(train["engine_id"].nunique()),
    "testing_engines": int(test["engine_id"].nunique()),
    "constant_columns": constant_columns,
    "average_lifespan": float(lifespan.mean()),
    "minimum_lifespan": int(lifespan.min()),
    "maximum_lifespan": int(lifespan.max())
}

with open(REPORTS / "dataset_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("Training dataset:", train.shape)
print("Testing dataset:", test.shape)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)
