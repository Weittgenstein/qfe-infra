# Derivatives, stochastic control and investor welfare

[Model index](../models.md) · [Workflows](../workflows.md) · [Reproduce the pricing and welfare comparison](../research_evidence.md#pricing-and-investor-welfare)

Use the physical measure **P** for return forecasts and scenario sampling.
Use **Q** with a stated numeraire for valuation. When a claim trades, the
ledger needs a price, fees and settlement terms. A model mark alone cannot
supply these. The [P and Q conventions](../architecture.md#shared-state-and-the-pq-boundary)
also apply when comparing learned policies with these benchmarks.

## Dynamics and claims

### Brownian paths and European prices

[Geometric Brownian motion](../../src/qfe_infra/stochastic.py) has exact
transitions here. Specify annual drift under P, a constant short rate under Q,
volatility and year fractions. [Black–Scholes and Monte Carlo](../../src/qfe_infra/derivatives/european.py)
and a [finite difference solver](../../src/qfe_infra/derivatives/difference.py)
price the same non-dividend European claim.

**Synthetic.** [European pricing](../../examples/european_pricing.py) sets spot
and strike to USD 100, maturity to one year, volatility to 20% and the rate to
5%. The call value is USD 10.45058. The [benchmark](../derivatives.md#reproduce-the-benchmark)
separates [sampling error](../../tests/test_stochastic.py) from
[grid convergence](../../tests/test_finite_difference.py). Matching a formula
under known dynamics gives no evidence about estimated market volatility.

### Discount curves, carry and daily variation margin

[Bootstrap](../../src/qfe_infra/derivatives/curves.py) positive discounts
from a dated par curve with every coupon pillar. Interpolate log discounts
within the curve. Supply the raw spot, income or storage and yield assumptions
known at valuation. ACT/365 Fixed and deterministic rates govern this comparison.

**Synthetic.** [python -m examples.forward_carry](../../examples/forward_carry.py) compares a
single delivery payment with daily futures cash flows. The [discounted amounts](../derivatives.md#curves-and-forwards)
differ even with a common initial quote. [Curve tests](../../tests/test_curves.py)
check repricing and information timing. There is no estimated stochastic-rate
convexity adjustment.

### Implied volatility by expiry

[Surface calibration](../../src/qfe_infra/derivatives/surface.py) selects
quotes available at the curve cutoff. Reserve both sides of a strike and expiry
before fitting one volatility per expiry to training prices. Supply a dated
chain, contemporaneous spot and curve. This restriction cannot fit a general smile.

**Synthetic.** [Two expiries](../../examples/option_surface.py) yield near-zero
[held-out price errors](../derivatives.md#dated-european-surface) within the
generating family. Raising withheld quotes by one cent leaves the fit unchanged.
[Tests](../../tests/test_surface.py) check discrete arbitrage restrictions.
The holdout is cross-sectional, with no claim about future volatility.

### Exercise, assignment and delivery

The [option account](../../src/qfe_infra/accounts/options.py) books a fixed
European series against an action-free stock. Supply the opening premium,
close marks, multiplier, expiry, settlement terms, stock sessions and fees.
Positive intrinsic value triggers exercise or assignment at expiry.

**Synthetic.** In the [covered call](../../examples/option_account.py), Friday
assignment creates pending strike cash and shares. Monday delivery leaves
USD 15,296 and zero shares. [Ledger checks](../../tests/test_option_account.py)
reconstruct the [cash flows](../derivatives.md#european-lifecycle).
No early exercise, assignment lottery or broker-specific threshold is modeled.

## Consumption and portfolio choice

### Merton solution and numerical HJB

[Preferences](../../src/qfe_infra/control/preferences.py) separate risk
aversion and intertemporal substitution. For constant investment opportunities,
specify an annual short rate, P drifts, positive definite covariance, horizon
and bequest. Compare the [Merton solution](../../src/qfe_infra/control/merton.py)
with [numerical policy iteration](../../src/qfe_infra/control/hjb.py).

**Synthetic.** The [two-asset study](../../examples/portfolio_control.py)
varies space and time grids separately. At 161 wealth nodes the [recursive case](../control.md#17d)
has 0.528% maximum relative value error at 256 steps despite a much smaller
equation residual. [Tests](../../tests/test_hjb.py) compare with the analytic
policy. The boundary condition depends on homogeneity.

### Predictable investment opportunities

The [state-dependent solver](../../src/qfe_infra/control/opportunity.py)
makes the Sharpe ratio affine in an observed mean-reverting state.
Supply its loading, reversion, volatility and correlation with stock shocks
alongside market parameters and preferences. The solution decomposes demand
into myopic and intertemporal hedge components.

**Synthetic.** [Policy replay](../../examples/policy_replay.py) includes a
solver example. At zero correlation the hedge vanishes. At zero loading the
[constant-opportunity limit](../control.md#17e) recovers Merton.
[Grid checks](../../tests/test_opportunity.py) test this mechanism with assumed
coefficients. A real predictor would also require estimation and availability dates.

### Trading bands and non-traded income

[Trading costs](../../src/qfe_infra/control/costs.py) create a no-trade
region for a finite-horizon investor. Supply gross returns, probabilities,
one-way fees and borrowing limits. The separate [income tree](../../src/qfe_infra/control/income.py)
adds labor income, its correlation with asset returns and a terminal liability.

**Synthetic.** [Policy examples](../../examples/policy_replay.py) give a
[four-period band](../control.md#17f) of about 0.363–0.465 at 1% cost.
[Zero-cost tests](../../tests/test_costs.py) recover the frictionless limit.
[Income tests](../../tests/test_income.py) distinguish [shortfall frequency and size](../control.md#17g).
Tree probabilities and preferences are scenario inputs.

### Continuous targets and discrete accounts

The [market simulator](../../src/qfe_infra/control/market.py) settles a
withdrawal and fractional allocation after the decision. [Policy replay](../../src/qfe_infra/control/replay.py)
also compares reduced trading frequency, whole-share execution, commissions
and slippage. Provide a policy factory, a horizon and a verified snapshot
with actions for a historical run.

**Synthetic and historical.** The [replay script](../../examples/policy_replay.py)
uses specified parameters even on historical bars. The [August 2020 AAPL check](../control.md#17h)
reconciled four fills and two actions to within USD 1.5e−11 in daily NAV.
[Tests](../../tests/test_policy_replay.py) check the ledger. Attributed differences
depend on the order of the changes.

## Joint studies

### Variance and term premia

[Matched premia](../../src/qfe_infra/joint/premia.py) compare the same payoff
and horizon. For variance, supply dated fixings, a discount curve and a strip
of options for log-contract replication. For rates, supply real-time resets,
activity and a survey forecast. An ARX under P and a shifted Gaussian law
under Q share innovation variance and persistence.

**Synthetic.** Run [joint research](../../examples/joint_research.py) with
`--study premia`. [Tests](../../tests/test_premia.py) compare the strip with
flat volatility and check curve recovery. The [results](../joint.md#18a--匹配方差与期限溢价)
depend on finite strike coverage and the common covariance restriction.

### Nonlinear revaluation and delayed hedging

[Revaluation](../../src/qfe_infra/joint/revaluation.py) uses P paths for
stock, rates and volatility. At each close a specified Q term structure
prices the legs and sets the next opening hedge. Provide dated positions,
paths, funding and costs. The model allows fractional shares and borrowing.

**Synthetic.** [Joint research](../../examples/joint_research.py) with
`--study scenarios` pairs 256 paths. [Hedging](../joint.md#18b--非线性组合重估)
reduces sample P&L dispersion from about USD 806 to USD 146.
[Tests](../../tests/test_revaluation.py) reconstruct wealth including exercise.
Margin, market impact and stock loan costs are absent.

### Equilibrium prices and consumption equivalent

[Policy study](../../src/qfe_infra/joint/policy.py) transfers two shock
estimates from [an RBC model](../economics.md#ce6) to a [consumption tree](../equilibrium.md).
It freezes structural and empirical rules on 240 model quarters. Each test
quarter starts with 100 units of wealth and charges one basis point on purchases.

**Synthetic, optionally calibrated with historical GDP.** Run [joint research](../../examples/joint_research.py)
with `--study policies`. [Tests](../../tests/test_joint_policy.py) independently
check Euler errors, optimal purchases and terminal consumption. The [welfare ranking](../joint.md#18c--结构情景与同一投资者)
reverses across calibrations. GDP growth alone cannot identify consumption risk or preferences.
