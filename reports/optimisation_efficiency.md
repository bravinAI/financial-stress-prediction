# Phase 6B — Optimisation and Regularisation Efficiency

- **Date:** 2026-10-31
- **Notebook:** `notebooks/06_optimisation_efficiency.ipynb`
- **Environment:** Existing Anaconda environment; Python 3.12.7, pandas 2.2.2, NumPy 1.26.4, scikit-learn 1.5.1, psutil 5.9.0. No packages installed.

## Verified Phase 5 setup

The existing engineered Logistic Regression uses `C=1.0`, `solver="liblinear"`, `max_iter=300`, `tol=1e-4`, and `class_weight=None`. It uses the default L2 penalty. The Phase 5 engineered frame has 451 columns before categorical one-hot expansion. Per fold, numeric features are median-imputed and standardized; categoricals are mode-imputed then one-hot encoded with `handle_unknown="ignore"`. Those learned preprocessing steps are inside the sklearn pipeline and fit only on that fold's training rows. Feature engineering is deterministic and row-local.

The Phase 4/5 comparison uses `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`, with 40,000 Train rows, 182 predictors, `ID` excluded, and 13,333–13,334 held-out rows per fold. Phase 6B recreated the same split definition and row order. All solver and regularization candidates used the same folds. No `Test.csv` was loaded.

## Experiment 1 — solver comparison

Compared the current `liblinear` solver with `newton-cg`, holding features, preprocessing, L2 penalty, `C=1`, `tol`, `max_iter`, class weights, seed, and validation partitions fixed. Both solvers converged in all three folds. Entries below are mean ± sample standard deviation across folds.

| Solver | Iterations | Fit wall time (s) | Process CPU time (s) | Log Loss | ROC-AUC | Brier | ECE (10 bins) | Mean sampled RSS increase (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 5 `liblinear` | 8.0 ± 0.0 | 31.01 ± 2.10 | 26.78 ± 1.17 | 0.30602 ± 0.00506 | 0.84785 ± 0.00569 | 0.09020 ± 0.00144 | 0.01006 ± 0.00583 | 481.12 |
| `newton-cg` | 11.0 ± 0.0 | **13.32 ± 1.35** | **17.95 ± 1.71** | 0.30602 ± 0.00504 | 0.84786 ± 0.00569 | 0.09021 ± 0.00144 | 0.01020 ± 0.00569 | 474.94 |

Newton-CG reduced mean fit wall time by about **57%** (about 2.33× faster in this run) and process CPU time by about **33%**. The three-fold result was consistently faster in every fold. Its validation metrics are effectively unchanged: Log Loss is the same at the displayed precision, ROC-AUC differs by 0.00001, Brier by 0.00001, and ECE by 0.00014. Sampled RSS increase was similar. Within-fold coefficient correlations between the solvers ranged from 0.975 to 0.999, despite some larger individual coefficient differences; predictions and aggregate metrics remained very close.

This is a meaningful local efficiency result, not a guarantee for another computer, data shape, or BLAS configuration. Iteration counts (8 versus 11) are algorithm-specific and were not used alone to claim speed.

## Experiment 2 — exploratory regularization comparison

A small L2 bracket around the existing `C=1` was compared, plus L1 at `C=1` using `liblinear`. Lower `C` means stronger regularization. Candidate means and sample standard deviations are from the same three validation folds:

| Candidate | Nonzero coefficients | Fit wall time (s) | Log Loss | ROC-AUC | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|---:|---:|
| L2, `C=0.3` | 463/463 | 27.72 ± 1.24 | 0.30530 ± 0.00485 | 0.84841 ± 0.00557 | 0.09002 ± 0.00140 | 0.00937 ± 0.00512 |
| L2, `C=1.0` (Phase 5) | 463/463 | 30.62 ± 1.81 | 0.30602 ± 0.00506 | 0.84785 ± 0.00569 | 0.09020 ± 0.00144 | 0.01006 ± 0.00583 |
| L2, `C=3.0` | 463/463 | 37.55 ± 1.34 | 0.30634 ± 0.00515 | 0.84760 ± 0.00576 | 0.09029 ± 0.00146 | 0.01031 ± 0.00565 |
| L1, `C=1.0` | 368–384/463 | 97.19 ± 17.21 | **0.30481 ± 0.00491** | **0.84896 ± 0.00552** | **0.08985 ± 0.00144** | **0.00889 ± 0.00438** |

All candidate fits converged. L1's mean fold-specific nonzero counts were 368, 384, and 374 of 463 (about 19% zero coefficients). The 20 most frequently selected coefficients displayed by the notebook were selected in all three folds. Phase 5 L2 `C=1` coefficient vectors had pairwise Pearson correlations 0.807, 0.824, and 0.790 across the three fold fits. L1 frequency across only three folds is a limited stability diagnostic; correlated monthly features can exchange selected coefficients.

L1 has the best observed mean for each of the four reported metrics, and the differences from L2 `C=1` had the same direction in each fold for Log Loss, ROC-AUC, and Brier. However, the gains are small (Log Loss improves by 0.00121, about 0.4%; ROC-AUC by 0.00111; Brier by 0.00035), L1 is about 3.2× slower than the existing L2 fit, and it removes only about one fifth of coefficients. ECE improved on average but was not better in fold 1. This is not enough evidence to retain L1 as the production candidate.

L2 `C=0.3` also improves the four mean metrics slightly over `C=1`, with about 9% less wall time, while `C=3` is slightly worse and slower. These are small exploratory differences, not an independent selection result.

## Validation decision and nested-CV limitation

The intended nested regularization procedure would have required 36 inner fits plus three outer refits. It was attempted, but after more than 20 minutes the kernel process had exited while nbconvert remained blocked and had not saved notebook outputs. There was no usable nested result. To avoid another prolonged run, the executed notebook reports the four-candidate comparison on the common three folds and explicitly labels it exploratory, as allowed in the instructions.

Because those same validation results are used to compare the regularization candidates, do not treat their apparent winner as an independent final estimate. In addition, Phase 5 feature-set selection already used these folds. The current comparison cannot remove that historical selection bias. No customer key or observation date is available, so hidden entity or time dependence may also make random stratified CV optimistic. Log Loss, ROC-AUC, Brier, and ECE are kept separate; no assumed official combined score is computed.

## Efficiency measurement limits

Fit wall time includes preprocessing and estimator `.fit()`, and excludes validation scoring. Process CPU time includes CPU used by the process's threads. RSS was sampled every 50 ms during fitting with psutil; it is process-level, includes already-loaded data and interpreter memory, and can miss brief peaks. It is not total system RAM or an exact peak allocation measurement. Timings may vary with background load, CPU frequency, warm caches and thread scheduling. Three folds are a small timing sample.

## Recommendation

- **Efficiency:** Newton-CG is a promising replacement for `liblinear` at the same Phase 5 L2 `C=1` setting. It converged on all folds, cut observed wall time substantially, and preserved validation metrics. Recheck its timing once under the intended repeatable deployment environment.
- **Regularization:** Keep Phase 5 L2 `C=1` as the reference for now. `C=0.3` is a small candidate improvement; L1 is numerically best in this exploratory run but costs much more and yields limited sparsity. Confirm any regularization change with an independent or nested validation design before retaining it.
- No final model selection or generalization claim is made. Test rows were not used, no prediction or submission file was created, and no Zindi action was taken.
