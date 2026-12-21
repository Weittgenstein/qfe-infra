# Phase 48 · Pricing away from the money

Which errors come from a model, a numerical method or a thin sample?
This [offline study](../examples/professional_pricing.py) uses synthetic
dividend-free USD claims under Q. Install the pricing extra. The second
command also needs the optional QuantLib Python package, tested at 1.44.1.

```bash
.venv/bin/python examples/professional_pricing.py
.venv/bin/python examples/professional_pricing.py --quantlib
```

## Rare exercise

[Monte Carlo pricing](../src/qfe_infra/derivatives/european.py) keeps the
original plain draws. The reporting rule has changed. When either expected
or observed positive payoffs under the proposal are below 30, the normal
interval is absent. A positive sample standard error remains available.
With no variation both are absent unless the value is known exactly.
This screen prevents reporting a precise-looking interval on a handful of
hits. The threshold is a heuristic. Checking the realized count selects a
subset of runs and can itself change conditional coverage.

For Gaussian [importance sampling](https://informs-sim.org/wsc98papers/091.PDF)
pass `sampling="importance"`. Write Z for a standard normal draw. When exercise
is less likely than one half, shift Z by the exercise boundary b in normal
units. Weight the discounted payoff by exp(−bZ − b²/2). This is the exact
density ratio. A hit under the proposal has probability one half. Otherwise
use the original draws. Positive payoff counts describe the sampling law.
The estimator uses the ordinary mean and sample variance of weighted payoffs.

Repeat the [S8 experiment](model_audit.md#two-reproducible-stress-tests) at
spot 100, rate 5%, volatility 20%, one year, 1,000 paths per seed and seeds
0–999. Errors use all runs. Coverage denominators count reported intervals.
The raw column reconstructs the former rule when sample variance was positive.

| Strike | Raw covered | Plain after screening | Shifted covered | Shifted 95% Wilson interval | Plain / shifted RMSE in USD |
| ---: | ---: | ---: | ---: | --- | ---: |
| 100 | 953/1000 | 953/1000 | 953/1000 | 93.8–96.4% | 0.44433 / 0.44433 |
| 150 | 930/1000 | 539/549 | 954/1000 | 93.9–96.5% | 0.08776 / 0.01265 |
| 180 | 703/916 | 0/0 | 942/1000 | 92.6–95.5% | 0.02463 / 0.00115 |
| 200 | 316/354 | 0/0 | 938/1000 | 92.1–95.1% | 0.01004 / 0.00021 |

At 180, none of the plain intervals met the new rule. The shifted estimate
improved precision at equal path count. These intervals describe pointwise
repeated sampling in one model. Seeds are shared across strikes and methods.

## Dated rates and stochastic volatility

The [cash flow adapter](../src/qfe_infra/derivatives/dated.py) discounts signed
payments with an optional continuous spread. The study uses explicit
unadjusted ACT/365 Fixed dates, zero settlement lag and a valuation cutoff
of 2023-12-01 19:00 UTC. Coupon pillars are 2024-01-01, 2024-05-01 and
2025-01-31 with annual par rates −2%, 1.2% and 2.1%. Cash flows of 2 on
2024-02-29 and 102 at the last pillar have PV 101.5332358633.

The [QuantLib comparison](https://quantlib-python-docs.readthedocs.io/en/latest/termstructures/yield.html)
builds fixed-rate bond helpers directly from the par contracts and fits a
log-linear discount curve. Absolute errors were below 2e−15 for discount
factors and annual continuous forwards and 2e−14 USD for PV. The adapter
serializes its calls and restores the process evaluation date. Run separate
processes if other code mutates QuantLib settings concurrently.

The optional [analytic Heston engine](https://quantlib-python-docs.readthedocs.io/en/latest/pricing_engines/options.html)
uses the project's curve. At spot and strike 100, initial and long-run
variance 0.04, annual mean reversion 2, volatility of variance 0.3 and
correlation −0.5, the final-expiry call was 9.54804 USD. Check put-call
parity and the small volatility-of-variance limit. These parameters are
assumptions. The example supplies no evidence of their historical fit.

## Strike interpolation and local volatility

The [mixture](../src/qfe_infra/derivatives/smile.py) follows the common-forward
case of [Brigo, Mercurio and Rapisarda](https://wwwf.imperial.ac.uk/~dbrigo/lognsmile.pdf).
Each regime uses a constant volatility. A single nonnegative weight vector
summing to one across all expiries preserves convexity in strike and
monotonicity in time at fixed normalized strike. Conditional variance at a
stock level is the posterior average of regime variances using lognormal
densities. [Tests](../tests/test_professional_pricing.py) recover it from
time and strike derivatives of normalized calls. The local diffusion and
the latent regime model can price path-dependent claims differently.

Supply only training quotes to `fit_smile`. It applies both availability
gates, checks the chain, tests the rank of pricing contrasts and reports
the simplex optimality gap and condition number. Calendar comparisons
assume deterministic rates. The exercise reserves both sides of every
intermediate strike at the final two expiries. Generated volatilities
12%, 25%, 46% have probabilities 0.50, 0.35, 0.15. Fitting the different
grid 13%, 23%, 48% to strikes 70, 80, …, 130 gave weights 0.52033,
0.32296, 0.15671 and a contrast condition number of 30.36. On 24 withheld
quotes the price RMSE was 0.01601 USD versus 0.30951 for one volatility
per expiry. The existing flat benchmark screens the full chain first.
Both models saw valid synthetic chains. Interpolation within a known model
family gives no forecast or market-calibration evidence.

## Exercise, monitoring and hedging

[Claims and hedge accounts](../src/qfe_infra/derivatives/claims.py) reuse
the Q model and payoff definition. The one-year at-the-money American put
was 6.08961 USD on 1,024 Cox–Ross–Rubinstein steps. Exercise is available
only on grid dates. Check refinement and the European limit of a call at
positive rates. For a put on the average of 12 equally spaced future levels,
20,000 paths at seed 118 gave standard errors 0.03938 and 0.00137 USD before
and after a unit geometric-average control. Its expectation uses the exact
covariance of log levels. The control coefficient is fixed before sampling.

`delta_hedge` sells one European claim, finances fractional rebalancing and
fees in a bank account, then unwinds and pays the terminal payoff. The final
cash balance is the hedge error. Changing later spots leaves earlier trades
unchanged. This diagnostic assumes immediate execution, continuous funding
and no collateral constraints. Use the [option lifecycle](derivatives.md#european-lifecycle)
for broker settlement mechanics.
