# Phase 6A — Mathematical Verification

- **Date:** 2026-10-31
- **Notebook:** `notebooks/05_calculus_verification.ipynb`
- **Environment:** Anaconda base; Python 3.12.7, pandas 2.2.2, NumPy 1.26.4, scikit-learn 1.5.1. No packages installed.

## Scope and safeguards

This is a numerical verification of derivatives for the existing Phase 5 aggregate-plus-log Logistic Regression pipeline (`C=1`, `solver="liblinear"`, `max_iter=300`, no class weights). The feature helper is unchanged. Its row-local financial features were computed on the selected rows; numeric imputation/scaling and categorical imputation/one-hot encoding were fit on the fitting subset, using the same preprocessing structure as Phase 5.

Only `data/raw/Train.csv` was read. The target and `ID` were removed from predictor columns. The model fit used 2,400 labeled training rows selected by `StratifiedShuffleSplit(random_state=42)`; eight separate actual Train rows were used for pointwise derivative checks. The eight labels were not used in derivative calculations. The zero-boundary check uses a temporary in-memory copy of one actual predictor row with ARPU set to zero. That probe is not an observation or training example. No raw data was written or changed. `Test.csv` was not read, and no predictions for the competition, submission files, or Zindi interactions were made.

## Derivations

Let $z_i$ be a row of the model’s transformed design matrix, $\beta_0$ the intercept, $\beta$ the coefficient vector, and $y_i\in\{0,1\}$ the label. The linear predictor and probability are

$$\eta_i=\beta_0+z_i^\top\beta,\qquad p_i=\sigma(\eta_i)=\frac{1}{1+e^{-\eta_i}}.$$

The average binary negative log-likelihood is

$$L(\beta_0,\beta)=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]
=\frac1n\sum_i[\log(1+e^{\eta_i})-y_i\eta_i].$$

Since $\sigma'(\eta)=\sigma(\eta)(1-\sigma(\eta))$, the derivative of each observation’s loss with respect to its logit is $p_i-y_i$. Therefore

$$\frac{\partial L}{\partial\beta_0}=\frac1n\sum_i(p_i-y_i),\qquad
\nabla_\beta L=\frac1n Z^\top(p-y).$$

The sigmoid second derivative follows by differentiating $p(1-p)$:

$$\sigma''(\eta)=p(1-p)(1-2p).$$

Writing $q_i=(1,z_i)$, $Q=[\mathbf1,Z]$, and $W=\operatorname{diag}(p_i(1-p_i))$, the Hessian including the intercept is

$$H=\nabla^2L=\frac1nQ^\top WQ.$$

For a direction $v$, the Hessian-vector product is

$$Hv=\frac1nQ^\top\{[p\odot(1-p)]\odot(Qv)\}.$$

For a transformed and scaled continuous feature

$$z_j=\frac{g_j(x_j)-\mu_j}{s_j},$$

where $\mu_j$ and $s_j$ are fitted on the model’s training subset, the probability effects for a linear logit are

$$\frac{\partial p}{\partial z_j}=p(1-p)\beta_j,\qquad
\frac{\partial p}{\partial x_j}=p(1-p)\beta_j\frac{g'_j(x_j)}{s_j}.$$

For $g(x)=\log(1+x)$, $g'(x)=1/(1+x)$ and $g''(x)=-1/(1+x)^2$. If this is the only model term depending on $x$, then

$$\eta'(x)=\frac{\beta_j}{s_j(1+x)},\qquad
\eta''(x)=-\frac{\beta_j}{s_j(1+x)^2},$$

$$\frac{d^2p}{dx^2}=p(1-p)\left[(1-2p)(\eta'(x))^2+\eta''(x)\right].$$

The selected Phase 5 aggregate-plus-log design retains raw `arpu` and adds `derived_log1p_arpu`; ARPU is not used in other engineered aggregates. Thus its raw-space logit derivative has contributions from both standardized columns:

$$\eta'(x)=\frac{\beta_{raw}}{s_{raw}}+
\frac{\beta_{log}}{s_{log}(1+x)},\qquad
\eta''(x)=-\frac{\beta_{log}}{s_{log}(1+x)^2}.$$

The same probability second-derivative formula then applies. The means $\mu$ do not appear in these derivatives, but the training-fold scales $s$ do.

## Numerical checks

Central finite differences were used for interior points. Coordinate-wise NLL gradients were checked across all **464 parameters** (intercept plus transformed design coefficients), evaluated at the fitted Phase 5 pipeline coefficients on 32 fitting rows. The Hessian-vector product was compared with a central difference of gradients in a fixed, unit-norm random direction.

| Check | Absolute discrepancy | Relative discrepancy |
|---|---:|---:|
| NLL gradient, maximum across coordinates | $8.36\times10^{-12}$ | $3.35\times10^{-8}$ maximum among components whose analytic or numeric magnitude exceeded $10^{-7}$ |
| NLL gradient, RMS across coordinates | $2.53\times10^{-12}$ | — |
| Hessian-vector product, maximum component | $1.04\times10^{-11}$ | $1.41\times10^{-10}$ relative L2 norm |
| Sigmoid first derivative, maximum over $\eta\in\{-4,-1,0,1.5,4\}$ | $2.09\times10^{-10}$ | — |
| Sigmoid second derivative, maximum over the same logits | $1.09\times10^{-8}$ | — |

The pipeline’s raw ARPU marginal effect and second derivative were compared with numerical differences on six separate actual Train rows. The maximum absolute / relative discrepancies were:

| Raw-space effect | Maximum absolute error | Maximum relative error |
|---|---:|---:|
| First derivative $dp/dx$ | $5.34\times10^{-15}$ | $1.34\times10^{-9}$ |
| Second derivative $d^2p/dx^2$ | $2.17\times10^{-15}$ | $6.09\times10^{-7}$ |

At the boundary $x=0$, `log1p` is defined and has right derivative 1, but a central raw-space difference would evaluate an invalid negative input. The notebook instead uses second-order one-sided forward-difference formulas with step $h=0.01$. For this in-memory boundary probe:

| Effect at $x=0$ | Analytical | One-sided numerical | Absolute error | Relative error |
|---|---:|---:|---:|---:|
| $dp/dx$ | 0.005820 | 0.005820 | $3.65\times10^{-7}$ | $6.30\times10^{-5}$ |
| $d^2p/dx^2$ | -0.005668 | -0.005665 | $3.00\times10^{-6}$ | $5.15\times10^{-4}$ |

The larger boundary discrepancies are consistent with finite-step truncation in one-sided differences. The step is finite, and the second derivative is more sensitive to it. This is not evidence of a formula mismatch; it is a numerical approximation whose error would change with step size.

## Execution issue and resolution

The first notebook run failed in the raw-feature probe because converting a mixed-type pandas row Series back into a DataFrame gave numeric values `object` dtype; NumPy `log1p` rejected those objects. The probe was corrected to preserve the original one-row DataFrame dtypes. The notebook then executed successfully. Final saved notebook inspection found **zero execution-error outputs**. The first-run failure did not modify the raw files or other project artifacts.

## Assumptions and limitations

- The gradient and Hessian checks are for the stated unregularized mean negative log-likelihood evaluated at the fitted coefficients. Phase 5’s model still uses its original regularized scikit-learn configuration; this exercise does not reproduce `liblinear`’s internal regularized objective or assess solver convergence.
- The full Phase 5 engineered feature set is used, but raw ARPU is a deliberately simple variable for chain-rule verification because only its raw and `log1p` columns depend on it. A raw transaction variable would affect several derived features and require differentiating the full aggregate chain.
- Numerical derivatives depend on the chosen step and floating-point precision. The boundary estimates use one-sided formulas; their errors are larger than the central differences at observed positive ARPU values.
- The small fit subset and pointwise checks do not establish predictive validity, calibration, external generalization, fairness, or causation. The labels of the eight derivative-check rows were not used.
- No polynomial features, feature selection, calibration experiments, regularization comparisons, test predictions, or official combined scores were evaluated.
