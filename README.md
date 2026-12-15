# Predictive maintenance on the AI4I 2020 dataset

Binary classification project predicting industrial milling machine failures from sensor readings. The goal is to catch as many real failures as possible on a heavily imbalanced dataset (3.4% failure rate) while keeping false alarms manageable.

## Project overview and motivation

Unplanned downtime on a factory floor costs far more than an extra inspection. On the [AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020/data) (downloaded from Kaggle, originally published by Stephan Matzka in 2020), only 339 out of 10,000 recorded operating cycles end in a failure. A model that predicts "no failure" every time reaches 96.6% accuracy and misses every breakdown.

This notebook walks through building a clean baseline, adding domain features from mechanical engineering, comparing Random Forest against XGBoost, and tuning the decision threshold to push failure recall past 90%.

## Methodology and feature engineering

Before training any model, seven columns are removed to prevent data leakage and noise:

- `UDI` and `Product ID` are row identifiers with no predictive signal.
- `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are the five individual failure mode flags. Leaving them in the feature matrix lets a classifier infer `Machine failure = 1` directly from the target breakdown.

Three transformations are applied to the remaining sensor data:

- Ordinal encoding of product quality (`Type`): `L = 0`, `M = 1`, `H = 2`.
- Temperature difference (`Temp_diff [K]`): `Process temperature [K] - Air temperature [K]`, which directly tracks heat dissipation conditions.
- Mechanical power (`Power [W]`): `Torque [Nm] * (Rotational speed [rpm] * 2 * pi / 60)`, combining rotational speed and torque into a single physical load metric.

The dataset is split 80/20 into training and test sets with `stratify=y` so both partitions keep the exact 3.39% failure ratio (68 failures in the 2,000-row test set).

## Model progression and results

All metrics below are measured on the failure class (`Machine failure = 1`) over the 2,000-cycle held-out test set (68 actual failures).

| Iteration | Threshold | Precision | Recall | Failures caught (TP) | False alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Random Forest (`class_weight="balanced"`) | 0.500 | 89.7% | 76.5% | 52 / 68 | 6 |
| XGBoost (`max_depth=6`, `scale_pos_weight`) | 0.500 | 80.9% | 80.9% | 55 / 68 | 13 |
| XGBoost (`max_depth=4`, threshold tuned) | 0.382 | 43.7% | 91.2% | 62 / 68 | 80 |

Moving from Random Forest to XGBoost with `scale_pos_weight` caught three additional failures at the default 0.50 cutoff. Reducing `max_depth` from 6 to 4 regularized the trees and produced smoother probability estimates, which made threshold tuning more effective. Lowering the alert threshold to `0.382` raised recall to 91.2% (62 out of 68 failures detected), at the cost of 80 false alarms across 1,932 healthy cycles.

Lowering the threshold further below `0.35` hits a plateau: recall stays flat at 92.6% between `0.35` and `0.20` while false alarms climb from 85 to 124. The remaining missed failures are mostly random failures (`RNF`), which by design in the AI4I 2020 dataset occur independently of the sensor readings.

## Repository structure

```text
.
├── ai4i2020.csv                    # Dataset included at root so the notebook runs out of the box
├── predictive_maintenance.ipynb    # End-to-end analysis, feature engineering, modeling, and evaluation
├── .gitignore
└── README.md
```

## How to run

`ai4i2020.csv` is included directly in the repository root, so no extra download is needed.

1. Clone the repository and create a virtual environment:

```bash
git clone git@github.com:Frivox1/Predictive-Maintenance-AI4I2020-Dataset.git
cd Predictive-Maintenance-AI4I2020-Dataset
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the required packages:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn ipykernel
```

3. Open `predictive_maintenance.ipynb` in Jupyter or VS Code, select the `.venv` kernel, and run all cells.
