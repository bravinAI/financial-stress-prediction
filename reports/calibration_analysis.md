# Phase 5 — Interpretation and Calibration Analysis

## Scope and leakage controls

The analysis uses labeled `Train.csv` only, excludes `ID`, and reuses the Phase 4 three-fold stratified outer split (seed 42). For each outer fold, the validation rows are held out from both model fitting and calibration fitting. Sigmoid and isotonic calibrators are learned by three-fold cross-validation inside the outer training fold using `CalibratedClassifierCV(ensemble=False)`. Imputation, scaling, and one-hot encoding remain inside each base-estimator pipeline. The result is an out-of-fold comparison; no calibration or model fitting uses `Test.csv`.

ECE is expected calibration error with 10 fixed-width bins. Reliability diagrams use uniform bins. ECE depends on binning and can be noisy in sparsely populated bins; it is reported as a diagnostic alongside Log Loss and Brier, not as a sole selection criterion.

## Fold-level results

Mean ± standard deviation across the three outer folds:

| Model | Log loss | ROC-AUC | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| Logistic Regression, uncalibrated | 0.37658 ± 0.00170 | 0.75134 ± 0.00336 | 0.11209 ± 0.00048 | 0.01891 ± 0.00068 |
| Logistic Regression, sigmoid | 0.37586 ± 0.00082 | 0.75134 ± 0.00336 | 0.11281 ± 0.00055 | 0.02843 ± 0.00343 |
| Logistic Regression, isotonic | 0.36986 ± 0.00337 | 0.75108 ± 0.00323 | 0.11048 ± 0.00024 | **0.00623 ± 0.00268** |
| Random Forest, uncalibrated | 0.35740 ± 0.00140 | 0.79511 ± 0.00760 | 0.10752 ± 0.00040 | 0.05121 ± 0.00427 |
| Random Forest, sigmoid | 0.34004 ± 0.00452 | 0.79511 ± 0.00760 | 0.10175 ± 0.00151 | 0.01560 ± 0.00133 |
| Random Forest, isotonic | **0.33796 ± 0.00407** | 0.79454 ± 0.00756 | **0.10149 ± 0.00135** | **0.00882 ± 0.00170** |

Calibration leaves ranking broadly unchanged, as expected: ROC-AUC is essentially stable. For the Random Forest, isotonic gave the best mean Log Loss and Brier among its three variants, with slightly lower mean ROC-AUC and substantially lower ECE than the uncalibrated forest. Sigmoid also improved its Log Loss, Brier and ECE. For Logistic Regression, isotonic improved Log Loss, Brier and ECE modestly; sigmoid slightly improved Log Loss but worsened Brier and ECE. Isotonic is flexible and can overfit; the modest three-fold experiment is evidence to validate further, not a final calibration decision.

The mean predicted probability stayed close to the 0.15 observed prevalence for all variants (roughly 0.1496–0.1512), so there is no large overall prevalence shift in these outer-fold predictions. This does not establish subgroup calibration or performance under a different test distribution.

## Reliability and interpretation

The reliability diagrams are embedded in `notebooks/04_model_interpretation_calibration.ipynb`. They display out-of-fold observed positive fraction against mean predicted probability for raw Logistic Regression and Random Forest, plus sigmoid and isotonic variants. The isotonic curves' lower ECE is consistent with the fold metrics; uniform-bin curves may omit bins with no predictions and should be read with that caveat.

Permutation importance used a Random Forest trained on fold 1's training partition and ROC-AUC measured on fold 1's held-out partition. It permuted each of the 182 original predictors separately, with three repeats and a 50% validation subsample. The largest average AUC drops were:

| Predictor | Mean ROC-AUC drop |
|---|---:|
| `m6_daily_avg_bal` | 0.02384 |
| `m3_daily_avg_bal` | 0.02203 |
| `m4_daily_avg_bal` | 0.02163 |
| `m2_daily_avg_bal` | 0.02079 |
| `m5_daily_avg_bal` | 0.01748 |
| `m1_daily_avg_bal` | 0.01722 |
| `m3_deposit_total_value` | 0.01436 |
| `m1_deposit_total_value` | 0.00935 |
| `m6_withdraw_highest_amount` | 0.00879 |
| `m5_withdraw_highest_amount` | 0.00876 |

The ranking suggests that balance, deposits, and withdrawals carry predictive signal in this fitted forest. It does not show that these variables cause financial stress. Correlated monthly measures can substitute for one another, so single-column permutation may understate shared importance or distort rankings. The small holdout subsample and three repeats also add Monte Carlo uncertainty. Target-by-feature medians and category rates in the notebook are descriptive, unadjusted associations and may reflect confounding.

## Recommendation and limitations

- Retain uncalibrated Logistic Regression, isotonic Logistic Regression, and both calibrated Random Forest variants for further validation; do not select solely from ECE.
- The isotonic Random Forest is a promising probability candidate on the present folds, while sigmoid is a lower-flexibility alternative. Validate calibration under a stronger split design and inspect subgroup reliability before using probabilities operationally.
- Do not interpret the importance ranking causally or assume it transfers to new users, time periods, or geography.
- Customer/time grouping is unavailable, making the current stratified estimates provisional. The competition's official combined score remains unresolved, so no combined score is calculated here.
- No test data was read, no prediction or submission file was created, and no Zindi action was taken.

## Reproduction

Run `notebooks/04_model_interpretation_calibration.ipynb` in the existing Anaconda environment. It appends its 18 outer-fold records to `reports/experiment_log.csv`, preserving previous Phase 4 and Phase 5 entries.
