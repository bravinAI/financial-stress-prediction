# Phase 5 — Feature Engineering Results

## Scope and method

This analysis uses the 40,000 labeled rows in `data/raw/Train.csv` only. The target is `liquidity_stress_next_30d` (15% positive). `ID` was excluded. Results use the Phase 4 `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` splits, preserving a fair comparison. Imputation, scaling and categorical encoding are fitted inside each training fold. The feature formulas themselves are deterministic row-level transformations using fields available in the training predictors; no target, test data, or fitted population statistics enter them.

The data dictionary covers 182 predictors (177 numeric and 5 categorical). There were no missing predictor cells in Train. The transaction data is strongly skewed and often zero-inflated: for example, monthly `transfer_from_bank_total_value` columns have roughly 72.6–73.2% zeros, skew around 10.7–14.2, and very large upper tails (99th percentile about 1.18–1.22 million, with observed maxima up to about 14.8 million). Monthly deposit totals also have about 39% zeros. These patterns support trying a monotone `log1p` compression, while preserving raw values for tree comparisons.

## Features investigated

The implementation is in `src/features/financial_aggregates.py`.

- `log1p` versions of nonnegative numeric monthly (`m1`–`m6`) features and `arpu` were compared with raw values. The transform reduces the influence of very large values without deleting observations or assuming a data error.
- Monthly inflow proxies combine transfer-from-bank, received-P2P, and deposit families; monthly outflow proxies combine paybill, merchant payment, money-send, and withdrawal families. From these, the pipeline derives value/volume totals, net flow, outflow share, net margin, zero-flow month counts, active-family counts, and recent-three versus older-three changes.
- Balance summaries include six-month mean, minimum, dispersion, M1-to-M6 change, and balance-to-average-outflow ratios.

These are operational proxies, not audited accounting quantities: the dictionary does not establish that every flow family is exhaustive, mutually exclusive, or measured in a specified currency. Ratios use a small `+1` denominator guard to avoid division by zero. No winsorization/clipping was applied because there is no evidence that high values are invalid. The raw-versus-`log1p` comparison is the outlier-sensitivity check here; a separate clipping sensitivity experiment remains open.

The full set grew from 182 to 451 columns (269 additions: 182 log features plus row-level aggregates). The new comparison included log-only Logistic Regression and aggregate-plus-log Logistic Regression and Random Forest. The helper computes features independently per row; sklearn preprocessing is fit within each fold.

## Cross-validation results

Entries are mean ± standard deviation across the three validation folds. Metrics are separate; no combined competition score is calculated.

| Model / feature set | Log loss | ROC-AUC | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| Phase 4 Logistic Regression, raw | 0.37658 ± 0.00170 | 0.75134 ± 0.00336 | 0.11209 ± 0.00048 | 0.01891 ± 0.00068 |
| Phase 4 shallow Random Forest, raw | 0.35740 ± 0.00140 | 0.79511 ± 0.00760 | 0.10752 ± 0.00040 | 0.05121 ± 0.00427 |
| Phase 5 Logistic Regression, log1p only | 0.33431 ± 0.00174 | 0.81060 ± 0.00372 | 0.10079 ± 0.00008 | 0.00850 ± 0.00148 |
| Phase 5 Logistic Regression, aggregates + log1p | **0.30602 ± 0.00506** | **0.84785 ± 0.00569** | **0.09020 ± 0.00144** | 0.01006 ± 0.00583 |
| Phase 5 shallow Random Forest, aggregates + log1p | 0.32365 ± 0.00419 | 0.84084 ± 0.00881 | 0.09700 ± 0.00147 | 0.04623 ± 0.00416 |

On these provisional folds, `log1p` alone improved all four metrics for Logistic Regression relative to its raw Phase 4 baseline. Adding the financial aggregates improved mean log loss, ROC-AUC and Brier further; ECE increased slightly versus the log-only model but remained below the raw LR ECE. The feature-engineered LR was strongest among the tested variants. Its fold-to-fold variability is modest, though these folds cannot account for possible customer or time clustering not described in the available data.

The summary statistics are descriptive associations, not evidence of causal effects. In fold 1's held-out rows, higher-risk rows tended to have lower monthly average balance medians, and several deposit/withdrawal feature medians differed. The separate permutation analysis is documented in `calibration_analysis.md`.

## Limitations and next steps

- Cash-flow proxies inherit the dictionary's definitions and should not be interpreted as verified income, spending, savings, or debt.
- The raw predictor values showed extreme tails, but the work did not determine whether individual extremes are erroneous. Do not remove or cap them without domain evidence.
- This phase used the same provisional stratified folds as Phase 4. If entity or time structure becomes available, redesign validation before relying on these estimates.
- The 451-column feature set is a candidate, not a final choice. Phase 6 should confirm validation design, check stability on alternate seeds/folds, and compare feature groups with controlled ablations before final model selection.
- No test rows were loaded; no prediction file or submission was generated.

## Reproduction

Run `notebooks/03_feature_engineering.ipynb` in the existing Anaconda environment. The notebook reads only `Train.csv`, retains the original predictors in memory, and appends fold-level records to `reports/experiment_log.csv` without replacing existing records. The raw files are unchanged.
