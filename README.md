<div align="center">

# Counterfactual Interference-Based Framework for Actionable Customer Churn Prediction

**Go beyond predicting who will leave: recommend what to do about it, within a budget.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

[Overview](#overview) • [Architecture](#architecture) • [Results](#results) • [Quick start](#quick-start) • [Limitations](#limitations)

</div>

---

## Overview

A churn score tells a retention team who is at risk, but not which action to take. This project connects churn prediction to feasible, budgeted retention offers on the IBM Telco Customer Churn dataset (7,043 customers).

| Capability | What it does |
| :--- | :--- |
| **Churn prediction** | Tunes and compares six classifiers with calibration analysis |
| **Actionable counterfactuals** | Suggests only feasible changes, such as contract upgrades or bounded discounts |
| **Interference analysis** | Measures whether two retention levers reinforce or overlap each other |
| **Uncertainty gating** | Uses a 10-member bootstrap ensemble to filter unreliable options |
| **Budget optimization** | Solves a Multiple-Choice Knapsack problem with at most one offer per customer |
| **Causal simulation** | Tests causal estimators where the true outcomes are known |

## Architecture

```mermaid
flowchart TD
    A[IBM Telco data] --> B[Validation and leakage audit]
    B --> C[60/20/20 split and preprocessing]
    C --> D[Churn models]
    D --> E[Interference analysis]
    D --> F[Constrained counterfactual generator]
    R[Actionability rules] --> F
    F --> G[Bootstrap uncertainty gate]
    G --> H[Budget optimizer]
    H --> I[Recommended offers]
    S[Synthetic causal simulator] --> T[Causal learners and policy evaluation]
```

## Results

**CatBoost on the held-out test set.** The leading models perform very similarly.

| ROC-AUC | PR-AUC | F1 | Brier | ECE |
| :---: | :---: | :---: | :---: | :---: |
| 0.8476 | 0.6693 | 0.5909 | 0.1346 | 0.0249 |

**Counterfactuals for 250 at-risk customers.**

| Measure | Unconstrained | Proposed |
| :--- | :---: | :---: |
| Predicted churn flipped | 100% | 100% |
| Feasible actions | 71.2% | **100%** |
| Mean action cost | $53.44 | $62.76 |

**Retention policies at a $2,500 budget** (lower-bound estimate of churn cases prevented).

| Random | Highest risk | Cost-aware | Proposed |
| :---: | :---: | :---: | :---: |
| 6.21 | 7.58 | 13.42 | **14.78** |

The proposed policy significantly outperforms random and highest-risk targeting. Its gain over the cost-aware baseline is **not** statistically significant.

> These are model-based predictions on observational data, not measured causal effects. The unconstrained baseline was allowed a wider action set.

## Quick start

```bash
git clone https://github.com/amirtha5591/customer-churn-prediction.git
cd customer-churn-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python experiments/run_all.py    # full pipeline
pytest                           # test suite
```

The pipeline downloads the dataset if it is missing, then writes metrics to `results/` and plots to `figures/`.

## Project structure

```text
├── configs/       # Domain constraints and experiment settings
├── data/          # Raw and processed data
├── experiments/   # Pipeline, notebook and paper builders
├── figures/       # Generated plots
├── notebooks/     # Results walkthrough
├── reports/       # Paper draft, technical report, literature notes
├── results/       # Metrics, statistical tests, saved models
├── src/           # causal, counterfactual, data, evaluation,
│                  # features, models, optimization, utils
└── tests/         # Automated tests
```

## Method notes

**Interference.** IBM Telco has no treatment logs or customer network, so cross-customer causal spillover cannot be identified from it. The project therefore uses two tracks:

- **Track A, Telco data:** measures interaction between actions on the *same customer*, using the model's predictions.
- **Track B, simulator:** studies confounding, interacting actions and peer spillover with known ground truth.

For two actions *j* and *k*, the interaction is `Φ = joint reduction − (reduction from j + reduction from k)`. A negative value means diminishing returns; a positive value means synergy.

## Limitations

- The dataset is a single cross-sectional snapshot with 26.5% churn.
- Action costs and offer acceptance are assumed.
- Causal evaluation is synthetic.
- Real retention impact needs a randomized field trial before deployment.

## Tech stack

Python, pandas, NumPy, SciPy (HiGHS), scikit-learn, XGBoost, LightGBM, CatBoost, Matplotlib, Seaborn, pytest
