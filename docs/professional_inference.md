# Phase 44 · Estimation and inference

[Estimators](../src/qfe_infra/econometrics/estimation.py) · [Independent checks](../tests/test_professional_inference.py) · [Earlier methods](econometrics.md)

The functions take an already frozen sample. Construct it with the
information set available at the forecast origin. Preserve row order
and use an entire date for joint time-series scores. A callback must
keep the same observations at every parameter vector.

```python
import numpy as np
from qfe_infra.econometrics.estimation import moments, posterior

z = np.random.default_rng(44).normal(size=(300, 2)) + 2
fit = moments(lambda p: z - p[0], [0.], efficient=True, lags=3)
print(fit.params, fit.diagnostics["j_pvalue"])
value, variance = fit.delta(lambda p: np.exp(p), lambda p: [np.exp(p)])
belief = posterior([[1.], [2.]], [-3., -2.], np.log([.4, .6]))
print(value, variance, belief.params)
```

## Choosing a criterion

* `likelihood` maximizes independent log-density contributions using
  statsmodels BFGS. The inverse observed information assumes a regular,
  correctly specified likelihood. Transform bounded scales before fitting.
* `moments` uses [SciPy least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
  on whitened average moments. Supply an economically justified weight or
  request two-step [GMM](https://www.huhuaping.com/projects/hansenEM/chapters_eng/chpt13-gmm.html).
  The second step inverts the first estimate of the long-run covariance.
  The sandwich uses the final scores. Choose ordered Bartlett HAC or
  independent clusters with no small-sample correction. The J test requires
  an overidentified, regular two-step solution and valid moment conditions.
* `simulated` matches observation-level moments on independent simulated
  panels using common random numbers across parameter evaluations.
  `indirect` matches auxiliary estimates on whole samples and adds the
  sample covariance across independent simulations divided by their count
  to the supplied sampling covariance. Smooth bindings and comparable
  sample designs are essential. Repeat across seeds and draw counts.
* `posterior` normalizes prior mass times likelihood in log space. Record
  quadrature weights, boundary mass and changes under grid refinement.
  Effective nodes measure concentration on this support. For a nonlinear
  decision, evaluate the objective at every node and average before
  optimizing. The delta method is a local approximation.

## When to withhold a claim

The Jacobian singular values measure local sensitivity in the chosen units.
An active bound or poor numerical rank suppresses conventional covariance
and J inference. The threshold is a numerical screen. For one endogenous
regressor, `ar_test` tests exclusion in the regression of y − β₀x on
controls and instruments. This Anderson–Rubin test can retain a wide or
disconnected set of coefficients when relevance is weak. Its classical F
reference requires iid Gaussian errors. HC1 is asymptotic. Neither version
establishes exclusion. Use `stability` for the OLS residual CUSUM under
the [statsmodels assumptions](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.breaks_cusumolsresid.html).
It tests a prespecified null and does not identify a causal break date.

For [staggered adoption](https://arxiv.org/abs/1803.09015), `cohort_effects`
compares each treated cohort with units untreated through the evaluation
date using changes from the quarter or session before adoption. Inputs
are equally spaced, with missing outcomes left missing. Cells without
enough paired observations are omitted. Standard errors assume independent
units within each cell. Cross-cell aggregation needs joint inference.
Interpretation requires parallel untreated changes, no anticipation,
noninformative attrition and a correctly observed adoption calendar.
The [existing panel and forecast estimators](econometrics.md) cover
other covariance structures and paired loss tests.

## Constrained estimation

The GMM, simulated moment and indirect inference routines start just
inside finite bounds and disable termination on a small relative change
in loss. A small first step from a constraint can otherwise look like
convergence. Before optimization they divide the residual vector by
the largest absolute entry across the starting residuals and Jacobian
(one if both vanish). A common factor preserves relative weights. The
reported distance, Jacobian and covariance use the original units.
They reject scaled first-order optimality errors above 1e−7. The
covariance gate treats a coordinate x as constrained if its distance
to a bound is at most 1e−6 × max(1, |x|).
Rescale parameters and moments before fitting. This numerical convention
cannot diagnose weak identification by itself. Try multiple starts and
inspect profiles before interpreting a local solution.
