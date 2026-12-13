from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "data" / "processed" / "train_processed.csv"
)

sns.set_theme(style="whitegrid")

print("AeroRUL - Exploratory Data Analysis")

# 1. Engine lifespan distribution

lifespan = df.groupby("engine_id")["cycle"].max()

plt.figure(figsize=(10, 6))

sns.histplot(lifespan, bins=20, kde=True)

plt.title("Turbofan Engine Lifespan Distribution")
plt.xlabel("Operational Cycles")
plt.ylabel("Number of Engines")

plt.tight_layout()
plt.savefig(FIGURES / "01_engine_lifespan.png", dpi=200)
plt.close()

print("[1/5] Engine lifespan chart generated")


# 2. Remaining Useful Life distribution

plt.figure(figsize=(10, 6))

sns.histplot(df["RUL"], bins=40, kde=True)

plt.title("Remaining Useful Life Distribution")
plt.xlabel("Remaining Useful Life (Cycles)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(FIGURES / "02_rul_distribution.png", dpi=200)
plt.close()

print("[2/5] RUL distribution generated")


# 3. Sensor correlation analysis

sensors = [
    c for c in df.columns
    if c.startswith("sensor_")
    and df[c].nunique() > 1
]

correlation = df[sensors + ["RUL"]].corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Sensor Correlation Matrix")

plt.tight_layout()
plt.savefig(FIGURES / "03_correlation_matrix.png", dpi=200)
plt.close()

print("[3/5] Correlation matrix generated")


# 4. Sensors associated with engine degradation

rul_correlation = correlation["RUL"].drop("RUL")

rul_correlation = rul_correlation.sort_values(
    key=lambda x: x.abs(),
    ascending=False
)

plt.figure(figsize=(10, 7))

rul_correlation.sort_values().plot(kind="barh")

plt.title("Sensor Correlation with Remaining Useful Life")
plt.xlabel("Pearson Correlation Coefficient")

plt.tight_layout()
plt.savefig(FIGURES / "04_sensor_rul_correlation.png", dpi=200)
plt.close()

print("[4/5] Sensor correlation ranking generated")


# 5. Engine degradation trends

top_sensors = rul_correlation.head(4).index

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for ax, sensor in zip(axes.flat, top_sensors):

    for engine_id in [1, 2, 3, 4, 5]:

        engine = df[df["engine_id"] == engine_id]

        ax.plot(
            engine["cycle"],
            engine[sensor],
            label=f"Engine {engine_id}",
            alpha=0.8
        )

    ax.set_title(sensor)
    ax.set_xlabel("Operational Cycle")
    ax.set_ylabel("Sensor Reading")
    ax.legend()

fig.suptitle("Engine Sensor Degradation Patterns")

plt.tight_layout()
plt.savefig(FIGURES / "05_degradation_patterns.png", dpi=200)
plt.close()

print("[5/5] Degradation patterns generated")

rul_correlation.to_csv(
    ROOT / "reports" / "sensor_rul_correlation.csv"
)

print("\nTop sensors associated with RUL:")
print(rul_correlation.head(10))

print("\nEDA COMPLETED SUCCESSFULLY")
print("Charts saved in reports/figures")