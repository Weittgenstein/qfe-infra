# Phase 49 · Portfolio uncertainty and future funding

How much capital can an investor commit now when the return forecast is
uncertain and a bill will fall due? The [example](../examples/professional_portfolios.py)
separates return risk, mean uncertainty, funding and state-contingent policy.
All inputs are synthetic. Run with the ML extra. The second command adds an
optional convex planning problem tested with CVXPY 1.10.0 and Clarabel 0.11.1.

```bash
.venv/bin/python examples/professional_portfolios.py
.venv/bin/python examples/professional_portfolios.py --convex
```

## Risk and views

[Factor and shrinkage estimates](../src/qfe_infra/risk/posterior.py) take
a timezone-aware return index and one joint availability time per row.
For delayed cells supply the latest required timestamp or prepare a dated
vintage before the call. The decision at 2022-12-30 00:00 UTC sees 259 of
260 simulated weekdays. One of four assets lacks the first 52 observations.

* [Ledoit–Wolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html)
  shrinks maximum-likelihood covariance toward a scaled identity. On the
  207 complete dates the fitted shrinkage was 0.02988.
* The factor model fits each asset with an intercept on its own visible
  rows. The systematic component uses common sample factor covariance.
  Specific risk uses residual sums of squares divided by residual degrees
  of freedom. A diagonal residual covariance assumes no omitted common shock.
  Annualization by 252 assumes additive variance across periods.
* [Black–Litterman](https://pyportfolioopt.readthedocs.io/en/latest/BlackLitterman.html)
  uses prior excess mean δΣw and mean covariance τΣ. A view matrix P
  measures the mean with independent Gaussian error of covariance Ω.
  The posterior uses a linear solve and Joseph covariance update. The
  [precision-form test](../tests/test_professional_portfolios.py) checks
  correlated views independently. The predictive covariance adds Σ to
  posterior mean uncertainty. Keep these two sources separate when using
  a robust objective.

With equal market weights, δ = 2.5 and τ = 0.1, a view A minus B of two
percentage points per year with three points of standard error raises
the spread from 1.21 to 1.89 points. Market weights and the view are
user assumptions. The model uses the factor risk estimate.

## Funding plan

The [multi-period program](../src/qfe_infra/risk/funding.py) follows the
[convex trading framework](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html).
Each row contains total return forecasts for a future period. Supply a
joint availability timestamp covering every forecast and constraint.
Inputs are per period, with consistent currency units. Only the first
action is eligible at the decision date. Replan after actual fills.

For dollar positions x, the score is terminal forecast wealth less the
sum of stage charges γ xᵀΣx / (2 W₀) and ρ √(xᵀUx). W₀ is initial wealth,
U is mean covariance and ρ is the radius of a separate
[uncertainty ellipsoid](https://www.cvxpy.org/examples/basic/socp.html)
at each date. This discounts the objective for adverse changes in means.
Balances still use the central forecasts. Adverse paths may violate
future funding limits.

Sales and purchases pay proportional charges on gross principal. Positions
are long only. Limits cover absolute turnover per asset in dollars, the
larger of buys and sales as a fraction of initial wealth and concentration
relative to post-fee wealth. Cash earns the safe return and must fund each
bill before the next trade. Reconstruct all balances from net trades and
check feasibility and objective within 2e−7 of initial wealth. A single-asset
analytic optimum and the original [minimum variance allocation](../src/qfe_infra/risk/optimizer.py)
provide independent comparisons.

The three annual bills are 5, 5 and 30 USD against 100 USD at inception.
At 20 bp fees, 2% cash interest and γ = 2, increasing ρ from zero to one
lowers initial risky holdings from 90.00 to 48.72 USD. Terminal forecast
wealth falls from 96.36 to 80.60 USD. These are fractional plans under
exogenous liquidity limits. Realized execution and protection against a
joint loss event require separate tests.

## Liability risk under adaptive decisions

The [wealth grid](../src/qfe_infra/control/income_grid.py) keeps the
[finite tree](../src/qfe_infra/control/income.py) assumptions. Binary asset
and income shocks have a fixed contemporaneous correlation. Income arrives
after each decision. Terminal utility extends CRRA linearly below a positive
floor. Backward induction bisects the directional derivative of an
interpolated continuation value. Forward transport splits probability between
adjacent wealth nodes and checks total mass, mean wealth and welfare.
Memory grows linearly with dates and grid size. The width of the reachable
domain can grow quickly, so check resolution at longer horizons.

| Three dates, liability 115 USD | First risky fraction | Mean shortfall, USD |
| --- | ---: | ---: |
| Full tree | 0.202997 | 0.213051 |
| 101 nodes | 0.183333 | 0.201018 |
| 501 nodes | 0.202800 | 0.212387 |
| 2,001 nodes | 0.202800 | 0.212844 |

With 24 dates, a liability of 160 USD and 2,001 nodes, increasing the floor
from 5 to 10 USD changed the initial weight from 0.5545 to 0.6916 and mean
shortfall from 5.89 to 7.74 USD. At the lower floor, 501 nodes gave 6.02
USD. The floor affects risk preferences near insolvency. Numerical
refinement alone cannot determine which preference is appropriate.
