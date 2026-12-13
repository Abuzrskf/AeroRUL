# AeroRUL — Aircraft Engine Predictive Maintenance & Health Analytics

An end-to-end engineering analytics project that predicts the
Remaining Useful Life (RUL) of simulated turbofan engines using
machine learning, time-series feature engineering and interactive
data visualization.

## Project Highlights

| Metric | Result |
|---|---:|
| Sensor observations analysed | 33,727 |
| Simulated engines | 200 |
| Predictive features engineered | 106 |
| Regression models benchmarked | 4 |
| Optimization experiments | 5 |
| Validation RMSE reduction against baseline | 60.00% |
| Cross-validation NASA penalty reduction | 73.75% |
| Cross-validation RMSE reduction | 15.31% |
| Independent test MAE | 19.75 cycles |

## Problem Statement

Unexpected engine degradation can increase maintenance costs
and operational downtime. Predictive maintenance uses historical
sensor measurements to estimate remaining component life.

AeroRUL investigates how machine learning and time-series
analytics can support engine health assessment and
demonstration maintenance prioritization.

## Dashboard Preview

### Fleet Health Overview

![Fleet Overview](screenshots/01_fleet_overview.png)

### Individual Engine Diagnostics

![Engine Diagnostics](screenshots/02_engine_diagnostics.png)

### Machine Learning Benchmarking

![Model Benchmarking](screenshots/03_model_benchmarking.png)

### Model Optimization Lab

![Optimization Lab](screenshots/04_optimization_lab.png)

### Model Explainability

![Explainability](screenshots/05_explainability.png)

## Technology Stack

- Python 3.14
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Plotly
- Joblib
- Git and GitHub

## Dataset

NASA Commercial Modular Aero-Propulsion System Simulation
(C-MAPSS), FD001 subset.

The dataset contains simulated turbofan engine degradation
measurements collected across multiple operational cycles.

| Dataset characteristic | Value |
|---|---:|
| Development engines | 100 |
| Independent test engines | 100 |
| Development observations | 20,631 |
| Test observations | 13,096 |
| Original sensors | 21 |
| Selected non-constant sensors | 15 |
| Operational settings | 3 |

The dataset is available through the NASA Prognostics
Data Repository.

## System Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS Dataset] --> B[Data Quality Validation]
    B --> C[Data Preprocessing]
    C --> D[Exploratory Data Analysis]
    C --> E[Time-Series Feature Engineering]
    E --> F[Engine-Wise Data Splitting]
    F --> G[Machine Learning Benchmarking]
    G --> H[Independent Evaluation]
    H --> I[Error Analysis and Explainability]
    I --> J[Model Optimization]
    H --> K[Streamlit Dashboard]
    J --> K
    I --> K
```

## Feature Engineering

The pipeline generates 106 predictive features using:

- Original sensor measurements
- Five-cycle rolling mean
- Ten-cycle rolling mean
- Five-cycle rolling standard deviation
- Ten-cycle rolling standard deviation
- Previous-cycle sensor measurements
- Cycle-to-cycle sensor changes
- Operational cycle

Rolling features use current and historical observations
without incorporating future sensor readings.

Engine-wise splitting prevents observations from the same
engine appearing in both training and validation partitions.

## Machine Learning Benchmark

Four regression models were evaluated using 20 held-out
validation engine endpoints.

| Model | MAE | RMSE | R² | NASA Score |
|---|---:|---:|---:|---:|
| Dummy Regressor | 45.19 | 49.69 | -0.8402 | 9492.65 |
| Linear Regression | 26.87 | 31.88 | 0.2426 | 1056.17 |
| Random Forest | 14.67 | 19.89 | 0.7052 | 180.60 |
| Histogram Gradient Boosting | 15.12 | 19.88 | 0.7056 | 235.60 |

Histogram Gradient Boosting was selected based on
validation RMSE.

Random Forest achieved a lower asymmetric NASA penalty,
demonstrating a trade-off between prediction error,
computational efficiency and overprediction penalties.

## Independent Test Evaluation

The original selected model was evaluated on 100 unseen
simulated engines.

| Metric | Result |
|---|---:|
| MAE | 19.75 cycles |
| RMSE | 27.71 cycles |
| R² | 0.5552 |
| Predictions within 10 cycles | 41% |
| Predictions within 20 cycles | 61% |
| Mean prediction bias | +10.81 cycles |
| NASA Score | 81,380.08 |

![Actual vs Predicted](reports/figures/06_actual_vs_predicted.png)

## Model Explainability

Permutation feature importance and residual analysis were
used to investigate prediction behaviour.

Key findings:

- Operational cycle was the most influential feature.
- The original model overpredicted RUL for 64% of test engines.
- Five engines contributed approximately 98.34% of the
  total asymmetric prediction penalty.
- Near-failure engines with actual RUL of 0–20 cycles
  achieved an MAE of 5.46 cycles.

![Feature Importance](reports/figures/10_feature_importance.png)

## Model Optimization

Five experimental configurations were evaluated using
five-fold engine-wise cross-validation.

| Experiment | MAE | RMSE | NASA Score |
|---|---:|---:|---:|
| Original Gradient Boosting | 22.315 | 28.847 | 6533.694 |
| Without operational cycle | 27.348 | 35.955 | 70045.059 |
| Capped training RUL | 18.768 | 24.431 | 1714.998 |
| Sensor-only capped RUL | 20.754 | 26.709 | 3685.530 |
| Low-RUL weighted training | 22.563 | 29.149 | 6273.785 |

### Optimization Outcome

Capping the training target at 125 cycles achieved:

- 73.75% reduction in asymmetric NASA penalty.
- 15.31% reduction in RMSE.
- 15.89% reduction in MAE.
- Reduction in mean prediction bias from +7.42 to -1.08 cycles.

These improvements refer to development cross-validation,
not independent test performance.

The original evaluated model and experimental optimized
candidate are maintained separately.

## Repository Structure

```text
AeroRUL/
├── dashboard/
│   └── app.py
├── src/
│   ├── inspect_data.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explainability.py
│   └── optimize.py
├── reports/
│   └── figures/
├── screenshots/
├── requirements.txt
├── run_pipeline.py
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the NASA C-MAPSS dataset and place the following
files inside `data/raw/`:

```text
train_FD001.txt
test_FD001.txt
RUL_FD001.txt
```

### 4. Execute the analytics pipeline

```bash
python run_pipeline.py
```

### 5. Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard runs locally at `http://localhost:8501`.

Raw datasets, processed datasets and trained model files
are excluded from version control and must be generated
locally.

## Limitations

- Uses simulated rather than operational aircraft engine data.
- The original model exhibits positive prediction bias.
- Extreme overpredictions dominate the NASA penalty.
- The optimized candidate requires fresh external validation.
- Maintenance priority thresholds are illustrative.
- Feature importance does not establish causation.
- Computational timings depend on hardware.

## Future Improvements

- External dataset validation
- Prediction uncertainty estimation
- Asymmetric loss optimization
- Real-time sensor ingestion
- Model monitoring and drift detection
- Cloud deployment

## Disclaimer

AeroRUL is an educational engineering analytics and machine
learning portfolio project. It is not certified or intended
for operational aviation maintenance decisions.

## Author

Shaikh Abujar Shaikh Shabbir

BE Computer Engineering | 2027

Interests: Data Analytics, Machine Learning, Predictive
Maintenance and Engineering Analytics.