# Baseline 1 — Owner-reported Zindi submission

This report preserves the project owner's account of one historical public submission. The row-level submission file and its ID/probability rows are not included in this publication preview.

## Provenance and reproducibility

The recorded submission used the Phase 5 aggregate-plus-log Logistic Regression implementation described in `feature_engineering_results.md` and `notebooks/03_feature_engineering.ipynb`:

- Row-local flow, balance, activity, and time-contrast features plus `log1p` features.
- Numeric median imputation and standardization; categorical most-frequent imputation and one-hot encoding with unknown categories ignored.
- Logistic Regression with `C=1.0`, `solver="liblinear"`, `max_iter=300`, no class weights, and `random_state=42`.
- The recorded submission format was `ID` and one probability column named `Target`.

The model-generation step was a one-off in-memory run. This repository has no saved fitted model or exact script/notebook for regenerating that submission. The submission CSV is excluded from this repository.

## Artifact-supported cross-validation

The Phase 5 three-fold CV report records Log Loss **0.30602 ± 0.00506** and ROC-AUC **0.84785 ± 0.00569**. Reaggregating the three matching rows in the fold-level experiment log reproduces the report's means and sample standard deviations, and the saved notebook output agrees. The model was not retrained for this publication preview.

## Owner-reported leaderboard metrics

The project owner reported that the submission was accepted and recorded these public results:

| Source | Log Loss | ROC-AUC | Public score |
|---|---:|---:|---:|
| Owner-reported public leaderboard result | 0.302089627 | 0.849633986 | 0.635225398 |

These leaderboard figures are **not independently verified**. No leaderboard receipt, screenshot, public result URL, or export is present in the project. The public score is recorded as reported; no formula is inferred from it.

## Limitations

- Validation used three folds and one random seed.
- Hidden repeated-customer or time dependence cannot be ruled out from the available fields.
- Public leaderboard performance does not establish private leaderboard performance or future generalisation.
- The exact submission-generation code and fitted estimator are unavailable.
