<div align="center">

<img src="assets/banner.svg" alt="Actionable Churn Prediction" width="100%">

# Counterfactual Interference-Based Framework for Actionable Customer Churn Prediction

**From "who will leave?" to "what should we do, for whom, and at what cost?"**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

[The problem](#-the-problem) • [Features](#-features) • [Abstract](#-abstract) • [Research questions](#-research-questions) • [Methodology](#-methodology) • [Results](#-results) • [Reproducibility](#-reproducibility) • [References](#-references)

</div>

---

## 🎯 The problem

A retention team has a list of at-risk customers and a limited budget. A churn score alone leaves four questions open.

| The team asks | This project answers with |
| :-- | :-- |
| What can we actually change? | Actionability rules |
| Do two offers together work better? | Interference analysis |
| How sure are we? | Bootstrap lower bounds |
| Who gets the budget? | Knapsack optimization |

## ✨ Features

<table>
<tr>
<td width="50%"><h3>🔮 Predict</h3>Six tuned classifiers with calibration analysis.</td>
<td width="50%"><h3>🧭 Recommend</h3>Feasible, budget-aware retention actions for each customer.</td>
</tr>
<tr>
<td><h3>🛡️ Verify</h3>Uncertainty gating, statistical tests and a causal simulator.</td>
<td><h3>💰 Allocate</h3>Exact optimization with at most one offer per customer.</td>
</tr>
</table>

## 🧩 Modules

| # | Module | Folder | Output |
| :-: | :-- | :-- | :-- |
| 1 | Data validation and preprocessing | `src/data` | Leakage-checked splits |
| 2 | Churn modeling | `src/models` | Calibrated probabilities |
| 3 | Counterfactual engine | `src/counterfactual` | Feasible actions |
| 4 | Budget optimizer | `src/optimization` | Offer list |
| 5 | Causal simulation | `src/causal` | Benchmarks against ground truth |

## 📄 Abstract

Customer churn models estimate who is likely to leave, but not which retention action is feasible, how actions interact, how certain a recommendation is, or how to spend a limited budget. This work links calibrated churn prediction, constrained counterfactual generation, bootstrap uncertainty estimation and Multiple-Choice Knapsack optimization. On the IBM Telco dataset (7,043 customers), CatBoost reaches a test ROC-AUC of 0.8476, and all 250 at-risk customers in the policy cohort receive valid, feasible recommendations. A synthetic structural causal model evaluates interference estimation against known ground truth.

**Keywords:** customer churn, counterfactual explanations, algorithmic recourse, causal interference, uncertainty quantification, knapsack optimization

## ❓ Research questions

| ID | Question | Short answer |
| :-- | :-- | :-- |
| RQ1 | Can counterfactual recommendations be both valid and feasible? | Yes, for all 250 test customers |
| RQ2 | Do retention levers interact? | Yes, the model shows both overlap and synergy |
| RQ3 | Does uncertainty-aware optimization improve budget allocation? | Beats simple targeting; gain over cost-aware is not significant |
| RQ4 | Does joint modeling recover interaction effects better? | Lower error in simulation, with caveats |

## 🏆 Contributions

1. Validity-first counterfactual generation under domain actionability constraints.
2. A second-order measure of interaction between retention levers.
3. Lower-confidence-bound gating using a 10-member bootstrap ensemble.
4. Exact budget-constrained allocation with a 0-1 Multiple-Choice Knapsack model.
5. A controlled simulator for confounding, multi-action interference and peer spillover.

## 🔬 Methodology

### Pipeline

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


### Formulation

**Interaction** between actions *j* and *k* under model *f*, where Δ is the reduction in predicted churn:

$$\Phi_{jk}(x) = \Delta_{jk}f(x) - \left[\Delta_j f(x) + \Delta_k f(x)\right]$$

**Lower confidence bound** over the bootstrap ensemble:

$$\mathrm{LCB} = \max\left(0,\ \mu_{\Delta} - 1.28\,\sigma_{\Delta}\right)$$

**Allocation** with benefit *v*, cost *c*, budget *B* and selection variable *z*:

$$\max \sum_{i,a} v_{ia} z_{ia} \quad \text{s.t.} \quad \sum_{i,a} c_{ia} z_{ia} \le B,\quad \sum_{a} z_{ia} \le 1,\quad z_{ia} \in \{0,1\}$$

Here *v* is the lower-bound benefit minus an interference penalty.

## ⚙️ Experimental setup

| Item | Setting |
| :-- | :-- |
| Split | Stratified 60/20/20: 4,225 / 1,409 / 1,409 |
| Models | Logistic regression, random forest, gradient boosting, XGBoost, LightGBM, CatBoost |
| Tuning | 5-fold stratified cross-validation |
| Statistics | DeLong, paired bootstrap, Wilcoxon, Benjamini-Hochberg FDR |
| Simulator | 5,000 customers in 250 clusters |

## 📈 Results

### 📊 Policy comparison at $2,500

```mermaid
xychart-beta
    title "Churn cases prevented (lower-bound estimate)"
    x-axis ["Random", "Highest risk", "Cost-aware", "Proposed"]
    y-axis "Cases" 0 --> 16
    bar [6.21, 7.58, 13.42, 14.78]
```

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

### Interaction between levers

| Pair | Φ | Reading |
| :-- | :-: | :-- |
| Two-year contract + 20% discount | -0.0522 | Diminishing returns |
| Tech support + 20% discount | +0.0331 | Synergy |

### Causal simulation

| Measure | Result |
| :-- | :-- |
| Interaction RMSE, independent learners → joint learner | 0.2316 → 0.0796 |
| Churn cases prevented at $2,500, proposed vs additive | 22.48 vs 22.31 (not significant) |

Part of the RMSE gain may come from data efficiency, since each independent model sees fewer rows.

### Transfer to independent judge models

| Method | CatBoost judges | Logistic regression judges |
| :-- | :-: | :-: |
| Proposed | 0.70 | 0.224 |
| Interference-aware baseline | 0.456 | 0.144 |
| Ustun recourse | 0.784 | 0.54 |

Ustun recourse transfers better than the proposed method, which is a direction for further work.

## 🚀 Reproducibility

Random seeds are fixed (split seed 42), and preprocessing is fitted on training data only.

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

### Project structure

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

## 🧠 Scientific scope

**Interference.** IBM Telco has no treatment logs or customer network, so cross-customer causal spillover cannot be identified from it. The project therefore uses two tracks:

- **Track A, Telco data:** measures interaction between actions on the *same customer*, using the model's predictions.
- **Track B, simulator:** studies confounding, interacting actions and peer spillover with known ground truth.

## ⚠️ Limitations and threats to validity

- The dataset is a single cross-sectional snapshot with 26.5% churn.
- Action costs and offer acceptance are assumed.
- Causal evaluation is synthetic.
- Real retention impact needs a randomized field trial before deployment.

## 🛠️ Tech stack

Python, pandas, NumPy, SciPy (HiGHS), scikit-learn, XGBoost, LightGBM, CatBoost, Matplotlib, Seaborn, pytest

## 🗺️ Roadmap

- [ ] Randomized retention field trial
- [ ] Multi-level treatments
- [ ] Customer lifetime value and offer acceptance modeling
- [ ] Interactive dashboard for retention analysts

## 📚 References

1. Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box. *Harvard JOLT*, 31(2).
2. Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining ML classifiers through diverse counterfactual explanations. *FAT\**.
3. Ustun, B., Spangher, A., & Liu, Y. (2019). Actionable recourse in linear classification. *FAT\**.
4. Karimi, A.-H., Schölkopf, B., & Valera, I. (2021). Algorithmic recourse: from counterfactual explanations to interventions. *FAccT*.
5. Hudgens, M. G., & Halloran, M. E. (2008). Toward causal inference with interference. *JASA*, 103(482).
6. Künzel, S. R., et al. (2019). Metalearners for estimating heterogeneous treatment effects. *PNAS*, 116(10).
7. Devriendt, F., Berrevoets, J., & Verbeke, W. (2021). Why you should stop predicting customer churn and start using uplift models. *Information Sciences*, 548.
8. Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
