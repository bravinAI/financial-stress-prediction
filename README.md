# Financial Stress Prediction Challenge

Exploratory work for Zindi's **Beginner Track: Financial Stress Prediction Challenge (October Edition)**. The project studies binary liquidity stress within the next 30 days using six months of mobile-money transaction summaries.

This repository contains research notebooks, fold-level records, reports, and row-local feature engineering. It does **not** contain a fitted model or a reproducible script for generating the historical submission. Competition files and row-level predictions are intentionally excluded.

## Results

### Artifact-supported cross-validation

The saved three-fold stratified cross-validation artifacts record the following result for aggregate-plus-log Logistic Regression:

| Evaluation | Log Loss (mean ± SD) | ROC-AUC (mean ± SD) |
|---|---:|---:|
| Three-fold CV, seed 42 | 0.30602 ± 0.00506 | 0.84785 ± 0.00569 |

Reaggregating the three matching fold records in `reports/experiment_log.csv` reproduces the reported means and sample standard deviations; the saved output in `notebooks/03_feature_engineering.ipynb` agrees. The model was not retrained for this publication preview. These are provisional estimates from one three-fold split design and do not establish performance on new customers or time periods.

### Owner-reported leaderboard result

`reports/baseline_1_zindi_submission.md` separately records a public leaderboard score of **0.635225398**, Log Loss **0.302089627**, and ROC-AUC **0.849633986**, as reported by the project owner. The project contains no leaderboard receipt or independent confirmation. The score and component metrics are not presented as verified results.

The project does not calculate an official combined score. The archived challenge notes record Log Loss and ROC-AUC weights but do not establish a reproducible aggregation formula.

## Repository layout

```text
notebooks/     Baseline and follow-up analysis notebooks (02–06)
reports/       Model methods, artifact-supported results, and fold-level log
src/           Row-local financial feature engineering
README.md
requirements.txt
.gitignore
```

## Data access

No competition data, sample submission, starter notebook, data dictionary, or row-level predictions are included. If you are authorized to access the challenge files, place them locally under `data/raw/` with the original filenames (`Train.csv`, `Test.csv`, and `data_dictionary.csv`). That directory is ignored by Git. The notebooks in this repository use `Train.csv`; they do not need `Test.csv` for cross-validation. Check [Zindi's general rules](https://zindi.world/rules) and the challenge-specific terms before obtaining or redistributing any data. The exact archived challenge page was unavailable during this preparation.

## Environment and reproduction

The core analysis environment recorded in the project reports used Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, scikit-learn 1.5.1, and psutil 5.9.0. The proposed pins are in `requirements.txt`; Matplotlib and Jupyter pins are based on the inspected local environment inventory. A clean installation and full notebook rerun have not been verified.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

The notebooks search upward from the current working directory for the project root. Start Jupyter from the repository root or set `FINANCIAL_STRESS_PROJECT_ROOT` to the repository path before starting Jupyter. The notebooks also require the competition training file at `data/raw/Train.csv`, which is not included.

## Important limitations

- No fitted model, inference pipeline, or persisted submission-generation program is included.
- The historical public leaderboard metrics are owner-reported and lack independent evidence in this repository.
- Validation uses three stratified folds and one seed. The available fields do not provide a reusable customer key or observation date for grouped or temporal validation.
- No final model-selection or independent test-set result is claimed.

## Licence

No repository-wide code licence is provided. No licence is inferred or added by this project. The code and any future third-party or challenge materials remain subject to their applicable rights and terms.

