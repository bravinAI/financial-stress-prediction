# Phase 4 — Baseline modelling results

- **Run date:** 2026-10-31
- **Environment:** Anaconda base, Python 3.12.7; pandas 2.2.2; NumPy 1.26.4; scikit-learn 1.5.1; SciPy 1.13.1; Jupyter nbconvert 7.16.4. No packages were installed.

## Scope and safeguards

This was a baseline framework run on the official labeled `Train.csv` only (40,000 rows). `Test.csv` was not loaded by the notebook, and no test labels, predictions or submission file were created. `ID` was excluded. The raw data was read only. Cross-validation is provisional because no reusable customer group key or date is provided.

One `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` partition was reused for every baseline. Each validation fold had 13,333–13,334 rows; each training fold had 26,666–26,667. Numeric median imputation, categorical most-frequent imputation and one-hot encoding were inside the fold pipeline. Logistic Regression also scaled numeric inputs inside that pipeline. The encoder used `handle_unknown="ignore"`. No preprocessing was fit globally.

The training prevalence is 15% (6,000 positive, 34,000 negative; 5.67:1 imbalance). Each constant baseline fold predicted its training-fold prevalence. No thresholds were selected. Reported metrics are separate; no official combined score was calculated.

## Models

1. **Constant prevalence:** fold-training prevalence for every validation row.
2. **Logistic Regression, unweighted:** `C=1`, `solver=liblinear`, `max_iter=300`.
3. **Logistic Regression, balanced:** same settings and folds, with `class_weight="balanced"`.
4. **Shallow Random Forest:** 50 trees, maximum depth 12, minimum leaf size 25, `max_features="sqrt"`, two workers, seed 42; no class weighting.

The forest settings deliberately bound runtime. These are initial baselines, not tuned or selected final model settings.

## Three-fold validation results

Values are mean ± sample standard deviation across the three folds. Lower is better for Log Loss, Brier and 10-bin ECE; higher is better for ROC-AUC. Fit time is seconds per fold on this PC.

| Model | Log Loss | ROC-AUC | Brier | 10-bin ECE | Mean predicted risk | Fit sec/fold |
|---|---:|---:|---:|---:|---:|---:|
| Constant prevalence | 0.42271 ± 0.00001 | 0.50000 ± 0.00000 | 0.12750 ± 0.00001 | 0.00001 ± 0.00000 | 0.15000 ± 0.00000 | 0.00 |
| Logistic Regression (unweighted) | 0.37658 ± 0.00170 | 0.75134 ± 0.00336 | 0.11209 ± 0.00048 | 0.01891 ± 0.00068 | 0.15060 ± 0.00219 | 6.31 ± 0.62 |
| Logistic Regression (balanced) | 0.60040 ± 0.00600 | 0.75336 ± 0.00438 | 0.20170 ± 0.00126 | 0.28124 ± 0.00157 | 0.43123 ± 0.00157 | 4.39 ± 0.41 |
| Random Forest (shallow) | 0.35740 ± 0.00141 | 0.79512 ± 0.00760 | 0.10752 ± 0.00040 | 0.05121 ± 0.00427 | 0.15041 ± 0.00198 | 13.15 ± 2.81 |

The full fold-level values and parameters are in `reports/experiment_log.csv`. The executed notebook also contains pooled out-of-fold metrics and reliability-bin summaries.

## Interpretation

- Both unweighted Logistic Regression and the shallow forest improve clearly over the constant-prevalence reference on both official component metrics.
- Among these tested settings, the shallow forest has the best mean Log Loss, ROC-AUC and Brier score. Its ROC-AUC varies more across folds than the logistic baselines, and its 10-bin ECE is higher than the unweighted Logistic Regression. Treat it as the strongest initial candidate, not as a final selection.
- Unweighted Logistic Regression has close mean predictions to the observed prevalence (0.15060 vs 0.15000) and the lowest non-constant ECE (0.01891). The forest’s mean predicted risk is also near prevalence, but its bin-level calibration gap is larger (0.05121).
- Class weighting changes the average logistic prediction to 0.43123 despite a 0.15 prevalence. It slightly raises ROC-AUC versus unweighted Logistic Regression (0.75336 vs 0.75134), but worsens Log Loss, Brier and ECE substantially. For this probability-scored task, balanced weighting is not supported by these validation results without a separate, justified probability recalibration study.
- A constant predictor has near-zero calibration error because it predicts prevalence; this does not make it discriminative (ROC-AUC is 0.5).

ECE is a coarse, bin-dependent diagnostic. Sparse high-risk bins, especially for the forest, can make its estimate noisy. Brier score combines calibration and discrimination; it is not a pure calibration measure.

## Leakage and limitations

The ID column was dropped before model construction. All data transformations were fitted inside each fold. The notebook reads only Train, and the experiment log records no Test rows. No direct target leakage was intentionally introduced. However, the dataset has no customer-level grouping key or timestamp, so repeated underlying customers or temporal dependence cannot be ruled out; stratified random folds may be optimistic if such hidden structure exists.

The comparison uses one seed, three folds, a single Logistic Regression setting, and one deliberately shallow forest configuration. It does not include confidence intervals, subgroup/fairness analysis, thresholding, hyperparameter search, calibration fitting, or an official combined score. The challenge-specific score page verifies Log Loss 60% and ROC-AUC 40% but does not specify metric normalization or the exact weighted-score formula; component metrics must remain separate.

## Recommendation after Phase 4

Keep the unweighted Logistic Regression and shallow Random Forest as baseline references. Before broader model improvement, confirm validation assumptions if an entity/time key becomes available. If proceeding, use repeated or otherwise strengthened validation only where justified, compare probability calibration without using Test, and document every added experiment. No model has been designated final, no prediction file was produced, and nothing was submitted to Zindi.
