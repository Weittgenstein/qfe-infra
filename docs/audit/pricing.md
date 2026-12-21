# Derivatives, stochastic control and investor welfare

[S8 audit](../model_audit.md) · [Model index and reproduction](../models/pricing.md)

The infrastructure supplies benchmarks, solvers and accounting checks. A project
specifies its own contracts, information set, predictors and preferences.
Keep [valuation under Q and forecasts under P](../architecture.md#shared-state-and-the-pq-boundary)
separate when scoring the decisions that follow. The examples below are
synthetic unless a historical input is identified.

## Dynamics and claims

### Brownian paths and European prices

**Validate** [Monte Carlo intervals](../../src/qfe_infra/derivatives/european.py)
in the tails. [Quadrature](../../tests/test_european.py) and
[grid refinement](../../tests/test_finite_difference.py) support the analytic
benchmark. S8 repeated the [one-year call](../derivatives.md#reproduce-the-benchmark)
with 1,000 paths per seed, seeds 0–999. Nominal 95% intervals covered the
exact price in 953 of 1,000 runs at strike 100. At strike 180 only 703 of
916 reported intervals covered it. Another 84 runs had zero hits and no
interval. Compare coverage and the fraction of missing intervals against
importance sampling at equal path counts.

### Discount curves, carry and daily variation margin

**Integrate** an independent comparison for the [curve bootstrap](../../src/qfe_infra/derivatives/curves.py).
[Repricing tests](../../tests/test_curves.py) assume complete coupon pillars,
ACT/365 Fixed and deterministic rates. With common initial quotes, the
[discounted cash flows](../derivatives.md#curves-and-forwards) give USD
174.965769 for daily variation and USD 174.832353 for terminal payment.
This measures realized timing. Stochastic rate convexity remains unestimated.
Match schedules and log interpolation in a second implementation. Require
agreement on all coupon discounts and off-cycle forwards through a leap day
with negative rates.

### Implied volatility by expiry

**Extend** [calibration](../../src/qfe_infra/derivatives/surface.py) beyond
one volatility per expiry. Four withheld quotes give [negligible error](../derivatives.md#dated-european-surface)
under that same assumption. [Tests](../../tests/test_surface.py) protect
the strike split. The full chain still determines acceptance before fitting.
Compare a constrained smile following [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646)
on dated chains. Reserve both sides of each test strike, report rejected
chains separately and require lower held-out price errors without introducing
calendar or butterfly arbitrage. This evaluates interpolation.

### Exercise, assignment and delivery

**Retain** the [European account](../../src/qfe_infra/accounts/options.py)
for one series on stock without corporate actions. Positive intrinsic value
triggers settlement. [Tests](../../tests/test_option_account.py) reconstruct
cash and physical delivery. The [covered call](../derivatives.md#european-lifecycle)
ends with USD 15,296 and zero shares. Move Friday's close one cent either
side of the strike and shock Monday's open. Require Friday's pending balances
to depend only on Friday's information. Early exercise and broker thresholds
remain outside this rule.

## Consumption and portfolio choice

### Merton solution and numerical HJB

**Retain** the [Merton solution](../../src/qfe_infra/control/merton.py) as
an oracle for [policy iteration](../../src/qfe_infra/control/hjb.py) with
constant opportunities and homogeneous boundaries. [Refinement tests](../../tests/test_hjb.py)
check consumption, weights and value. At 161 wealth nodes and 256 steps the
[recursive example](../control.md#17d) has 0.528% maximum relative value
error despite residuals below 1e−9. Widen the wealth domain at fixed log
spacing and compare policies at shared interior nodes to isolate boundary
effects before adding wealth-dependent constraints.

### Predictable investment opportunities

**Validate** the [single-asset solver](../../src/qfe_infra/control/opportunity.py)
near the reflecting limits of the observed mean-reverting predictor. The
Sharpe ratio is affine. [Tests](../../tests/test_opportunity.py) recover
[constant opportunities](../control.md#17e) at zero loading and zero hedge
demand at zero correlation. Enlarge the state domain and refine the grid
to preserve monotonicity. Measure changes in hedge weights within two
stationary standard deviations. A project using an estimated signal still
needs dated estimates and separate out-of-sample welfare scores.

### Trading bands and non-traded income

**Extend** the [income tree](../../src/qfe_infra/control/income.py) beyond
five periods only with a scalable solver. Binary return and income shocks
produce four branches per step. [Budget tests](../../tests/test_income.py)
check nonanticipating choices. The separate [trading bands](../../src/qfe_infra/control/costs.py)
recover the [zero-cost limit](../../tests/test_costs.py). Compare a wealth
grid against the full small tree under the same liability and utility
floor. Require convergence of initial weights and mean funding deficits,
and measure sensitivity to the floor.

### Continuous targets and discrete accounts

**Validate** [policy replay](../../src/qfe_infra/control/replay.py) when
trading frequency interacts with costs. [Ledger tests](../../tests/test_policy_replay.py)
support the account. The [August 2020 AAPL check](../control.md#17h)
matched daily NAV within USD 1.5e−11 across four fills and two actions
using assumed preferences and return parameters. Attribution follows one
sequence. Replay daily and weekly whole-share policies with and without
charges on identical bars. Report the interaction in terminal NAV and
withdrawals, reconciling both paths to the same total change.

## Joint studies

### Variance and term premia

**Validate** the [matched payoffs](../../src/qfe_infra/joint/premia.py)
under alternative identifying assumptions. [Tests](../../tests/test_premia.py)
check strip convergence and Gaussian convexity. The [401-strike example](../joint.md#18a--匹配方差与期限溢价)
replicates flat variance within 6.24e−6. Finite wings omit tail prices.
Widen the strip at fixed spacing and record the premium change. For rates,
relax the common persistence assumption. Vary Q persistence alone and refit
the deterministic shifts. At fixed yields and P forecasts the term premium
must stay constant even as convexity changes.

### Nonlinear revaluation and delayed hedging

**Reference only** for hedge effectiveness. The [scenario ledger](../../src/qfe_infra/joint/revaluation.py)
uses prescribed Q marks at the close and fractional opening trades with
borrowing. [Tests](../../tests/test_revaluation.py) reconcile expiry. Hedging
reduced P&L standard deviation from about USD 806 to USD 146 across
[256 paired paths](../joint.md#18b--非线性组合重估). Margin and stock loan
costs are absent. Apply opening gaps and borrow limits to the same paths.
Reconcile rejected trades and compare tail losses including residual exposure.

### Equilibrium prices and consumption equivalent

**Reference only** for the [GDP-to-consumption mapping](../../src/qfe_infra/joint/policy.py).
GDP growth alone cannot identify consumption risk or preferences. Rules
freeze after 240 model quarters. The [welfare ranking](../research_evidence.md#pricing-and-investor-welfare)
reverses when historical GDP replaces synthetic calibration inputs. Both
markets remain simulated. [Independent checks](../../tests/test_joint_policy.py)
cover purchases and terminal consumption. Under common shocks vary the mapping
and propagate parameter uncertainty. Report how often the ordering reverses
for Euler errors, return errors and consumption equivalents separately.
