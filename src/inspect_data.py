from pathlib import Path
import pandas as pd

print("AeroRUL - Dataset Verification")

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+", header=None, names=columns
)

test = pd.read_csv(
    DATA_DIR / "test_FD001.txt",
    sep=r"\s+", header=None, names=columns
)

rul = pd.read_csv(
    DATA_DIR / "RUL_FD001.txt",
    sep=r"\s+", header=None, names=["RUL"]
)

print("Training shape:", train.shape)
print("Testing shape:", test.shape)
print("Training engines:", train["engine_id"].nunique())
print("Testing engines:", test["engine_id"].nunique())
print("RUL labels:", len(rul))
print("Missing values:", train.isnull().sum().sum())
print("\nDataset loaded successfully!")
