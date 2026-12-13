from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent

scripts = [
    "inspect_data.py",
    "preprocessing.py",
    "eda.py",
    "feature_engineering.py",
    "train.py",
    "evaluate.py",
    "explainability.py",
    "optimize.py"
]

required_files = [
    "train_FD001.txt",
    "test_FD001.txt",
    "RUL_FD001.txt"
]

print("=" * 65)
print("AeroRUL - Automated Analytics Pipeline")
print("=" * 65)

for filename in required_files:
    if not (ROOT / "data" / "raw" / filename).exists():
        sys.exit(f"Missing dataset file: {filename}")

for folder in [
    "data/processed",
    "reports/figures",
    "models"
]:
    (ROOT / folder).mkdir(
        parents=True, exist_ok=True
    )

start = perf_counter()

for index, script in enumerate(scripts, start=1):

    print(
        f"\n[{index}/{len(scripts)}] Running {script}",
        flush=True
    )

    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / script)],
        cwd=ROOT
    )

    if result.returncode != 0:
        sys.exit(f"Pipeline failed at {script}")

elapsed = perf_counter() - start

print("\n" + "=" * 65)
print("PIPELINE COMPLETED SUCCESSFULLY")
print(f"Total execution time: {elapsed:.2f} seconds")
print("=" * 65)

print("\nLaunch dashboard:")
print("python -m streamlit run dashboard/app.py")