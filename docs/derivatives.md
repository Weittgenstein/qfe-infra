# Stochastic analysis and European pricing

## Brownian increments and stock paths

The [shared routines](../src/qfe_infra/stochastic.py) use model years.
The numerical grid is independent of exchange sessions. Supply a strictly
increasing grid starting at zero. Prices are in one currency per share,
drifts and continuously compounded rates in decimals per year and volatility
in decimals per square root year.

```python
from qfe_infra.stochastic import GBM, brownian_increments

times = [0, .25, .5, 1]
dw = brownian_increments(times, paths=8192, seed=1601,
                         correlation=[[1, -.4], [-.4, 1]])
physical = GBM(spot=100, volatility=.2, drift=.08, measure="P")
pricing = GBM(spot=100, volatility=.2, drift=.05, measure="Q")
levels = physical.paths(times, dw[:, :, 0])
mean, variance = physical.moments(1)
```

The array axes are path, interval and Brownian factor. The covariance in
each interval is its length times the specified correlation matrix. Use a
local [NumPy Generator](https://numpy.org/doc/stable/reference/random/generator.html)
with PCG64. Hold the seed, grid, factor ordering, code and numerical environment
fixed for replay. Cholesky handles positive definite inputs. Singular
correlations use a symmetric eigendecomposition and clip only roundoff-scale
negative eigenvalues. Reject an indefinite matrix.

For a non-dividend-paying stock with constant coefficients,
`dS/S = b dt + σ dW`. A path includes the initial spot and uses the exact
transition `S(t) = S(0) exp((b − σ²/2)t + σ W(t))`. Its level mean is
`m = S(0) exp(bt)` and variance is `m² expm1(σ²t)`. This eliminates time
discretization bias for these observations. To compare coarse and fine
paths with the same noise, sum the fine increments within each coarse step.

Under P, b is the physical expected return. Under Q, b is the constant
short rate r with the money-market account as numeraire. Discounted prices
are martingales under Q. The two processes specify separate laws.
Sharing shocks is a numerical coupling. No likelihood ratio or empirical
forecast is inferred. See the [P/Q boundary](architecture.md#shared-state-and-the-pq-boundary).

## European claims

```python
from qfe_infra.derivatives import EuropeanOption, black_scholes, monte_carlo

option = EuropeanOption(kind="call", strike=100, maturity=1)
analytic = black_scholes(pricing, option)
estimate = monte_carlo(pricing, option, paths=100_000, seed=1604)
```

All pricers require Q and value the payoff on one share in today's currency.
For a [European option under Black–Scholes](https://ocw.mit.edu/courses/18-642-topics-in-mathematics-with-applications-in-finance-fall-2024/resources/18642-lecture-21-version-2_mp4/),
the value is the expectation of the terminal payoff discounted by `exp(−rT)`.
Both `call` and `put` accept zero remaining time, zero volatility and negative
rates. In deterministic cases apply the payoff sign to spot minus discounted
strike, floored at zero. For stochastic claims the analytic reference
uses the normal tail function and put–call parity. Tests also integrate
each discounted payoff directly against the normal density.

Monte Carlo uses one exact step and independent paths. The reported standard
error is the sample standard deviation of discounted payoffs divided by the
square root of the path count. The 95% interval uses a normal approximation.
Inspect `positive_payoffs`. Rare events can make this approximation poor.
A stochastic sample with no measured dispersion reports unavailable error
and interval (`None`). Only deterministic values have a known zero error.

## Finite differences

Install the optional solver with `.venv/bin/python -m pip install -e ".[pricing]"`.
It uses SciPy's [public banded solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_banded.html)
and imports SciPy only for a nondegenerate PDE solve. The GBM, analytic and
Monte Carlo APIs need only the base environment.

```python
from qfe_infra.derivatives import finite_difference

price = finite_difference(pricing, option, space_steps=640, time_steps=256, log_width=2)
```

In the backward pricing equation let τ be time remaining, B = K exp(−rτ),
y = S/B and V = B u(y,τ). The drift and discount terms cancel, leaving

```text
∂u/∂τ = (σ² y² / 2) ∂²u/∂y²
u(y,0) = max(±(y − 1), 0)
```

The application fixes the far boundaries at scaled intrinsic value. Use
an even number of equal log intervals on [−L,L] so the payoff kink sits
at y=1. The solver differentiates and interpolates in y, preserving affine
payoffs and hence parity up to roundoff. The default L is the absolute log
forward moneyness plus eight total standard deviations and σ²T/2. When
setting `log_width` explicitly, check truncation by expanding L at fixed
spacing. A forward outside the open interval fails.

The shared `diffusion_generator` centers the first and second derivatives
on nonuniform nodes and rejects negative off-diagonal weights. The
[pricing solver](../src/qfe_infra/derivatives/difference.py) uses
[Rannacher startup](https://people.maths.ox.ac.uk/~gilesm/files/giles_carter.pdf)
to damp the payoff kink. Four backward Euler half steps replace the first
two full intervals. Crank–Nicolson covers the rest. Tests compare a small
banded solve with dense equations whose coefficients come from matching
the action of the generator on constant, linear and quadratic functions.

## Reproduce the benchmark

```bash
.venv/bin/python examples/european_pricing.py --seed 160401
```

This offline study writes a fresh directory under `outputs/european-pricing`
or `--output-dir` and prints the path to `summary.json`. The JSON records
the inputs, random streams, code hashes, library versions, estimates and
acceptance checks. A failed numerical check produces a nonzero exit.
The scenario uses spot and strike of USD 100, one year to maturity, P drift
8%, short rate 5%, volatility 20% and no dividends. All inputs are synthetic.
The prices have no execution or settlement role.

| Evidence | Controlled comparison |
| --- | --- |
| `covariance.csv` | Use 65,536 paths, four unequal intervals and two factors with correlation −0.4. Divide increments by √Δt. Check the full block covariance, including cross-interval entries, against Gaussian sampling errors. |
| `moments.csv` | Compare P means and average squared deviations from the analytic means with their targets. Under Q check discounted levels and, after the first interval, average discounted changes conditional on the preceding discounted price being below or at least the initial spot. |
| `monte_carlo.csv`, `replicates.csv` | Use 16 independent streams. Within each stream, use nested path counts from 4,096 to 262,144 in factors of four, sharing draws across calls and puts. Show the first stream's estimate and interval, the empirical RMSE across streams and the root mean square of their estimated standard errors. |
| `finite_difference.csv` | Refine space from 80 to 640 intervals at 256 time steps. At 640 intervals compare 8 through 64 time steps with 1,024 steps on the same grid. Widen the domain from L=2 to L=3 at fixed Δlog y and Δt. Record both analytic and comparison errors. |

Sampling diagnostics use a five-standard-error tolerance for standardized
increment means, covariances, moment checks and the first stream's price
errors. These are reproducibility checks on a fixed benchmark. Finite
conditioning sets cannot establish the martingale property in general.
The log–log slope of the RMS standard error against path count must lie
between −0.55 and −0.45. Report the empirical RMSE slope separately.
An individual realization's error need not fall at every refinement.

For both options the absolute spatial error at 640 intervals must be below
USD 0.001, the time comparison error at 64 steps below USD 0.0002 and
both slopes against grid spacing between 1.9 and 2.1. The wider-domain
price change must be under USD 1e-9 and put–call parity error under USD
1e-10. These thresholds apply to this smooth, constant-coefficient example
with the strike and valuation point on the refinement grids.

## Curves and forwards

Run `.venv/bin/python -m examples.forward_carry` from the project root.
[DiscountCurve](../src/qfe_infra/derivatives/curves.py) uses a deterministic
USD money-market account and ACT/365 Fixed. Each synthetic `ParRate` starts
at par on the UTC valuation date and supplies every coupon date. Use the
latest observation that day and latest publication for that observation,
requiring both publication and availability by the cutoff. Keep the selected
revisions. Do not treat macro constant-maturity yields as zero rates.

For annual coupon c, accruals α and final date n, solve
`Dₙ = (1 − c Σᵢ<ₙ αᵢ Dᵢ) / (1 + c αₙ)`. Require every earlier coupon pillar.
Allow negative rates with positive discount factors. Interpolate log discounts
as in [QuantLib DiscountCurve](https://quantlib-python-docs.readthedocs.io/en/latest/termstructures/yield.html).
No extrapolation. Forward rates are annual continuous rates.

Supply a contemporaneous, unadjusted spot. The prepaid value A is spot less
discounted known cash income through delivery, or spot times `exp((storage − yield) T)`
for continuous proportional carry. The delivery price is A/D and a long
forward struck at K is worth A − KD. The caller controls the information date
of spot and income assumptions. No stochastic-rate convexity adjustment.

The example sets spot to give a fair forward of 100 at the March 11 close
and assumes the same futures quote at the next open. The
[15C clearing ledger](backtesting.md#futures-account) uses the dated contract
and [normal futures rounding](https://www.cmegroup.com/clearing/files/CME-Money-Calculations-Futures-and-Options.pdf).
Two contracts at USD 50 per point end at 101.75. The daily flows are
125, −75 (including a +25 correction), 150, 0 and −25 USD. Total 175 USD,
fees 4 USD, closing cash 15,171 USD. With 5% simple annual funding, the realized
gross flows discounted to March 11 give 174.965769 USD versus 174.832353 USD
for one terminal payment. The timing comparison excludes fees, margin funding
and reinvestment. These realized values are distinct from the zero entry PV.

## Dated European surface

Run `.venv/bin/python examples/option_surface.py` with the pricing extra.
[calibrate_surface](../src/qfe_infra/derivatives/surface.py) takes a USD
curve, a contemporaneous non-dividend spot and timestamped per-share prices
for one asset. The curve's cutoff also controls quote selection. The example
is a synthetic snapshot, with no bid/ask spread or stale intraday quotes.
For each expiry use the equivalent continuous rate −log(D)/T under Q.

Require positive time value and finite implied volatility. Use
[put-call parity](https://www.optionseducation.org/advancedconcepts/put-call-parity)
to express each side as a normalized call, with strike KD/S and premium C/S.
Require decreasing convex prices from (0, 1) with slopes in [−1, 0].
At earlier strikes compare to the upper bound given by later call chords,
using the last price as an upper bound beyond the last strike. Reject violations
with the offending key or expiry. These are necessary discrete checks.
They do not certify a continuous [arbitrage-free surface](https://arxiv.org/abs/1204.0646).

Reserve (expiry, strike) pairs before fitting. A quote on either side of a
reserved pair stays out of training. Use [Brent inversion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html)
and initialize [bounded least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
at the median training IV. Fit one volatility per expiry with equal weights
on USD price errors and reject decreasing total variance. A smile will leave
residuals. The report retains selected quotes, individual IVs, fitted values,
signed errors, split and [Greeks](https://www.optionseducation.org/advancedconcepts/volatility-the-greeks).
Theta is calendar decay per year at constant rate and volatility. Vega and
rho use a unit change in annual volatility and continuous rate. Scale by
0.01 for one percentage point. Central bumps and the pricing PDE check the signs.

On the 2024-03-11 synthetic chain, 16 training quotes recover 22% and 24%.
Four withheld quotes at strike 105 give USD 1.28e−14 RMSE with SciPy 1.18.1.
Moving just those quotes up one cent changes holdout RMSE to one cent and
leaves the fit unchanged. This tests cross-sectional repricing within a
known model family. It provides no time-series forecast or live market evidence.

## European lifecycle

Run `.venv/bin/python examples/option_account.py`. In
[accounts.options](../src/qfe_infra/accounts/options.py), pass an
`OptionBook` to `replay_option`, then call `reconcile_option(rows, book)`.
Use one fixed European series and one action-free underlying in USD.
Supply sessions from the order close to the delivery close, in order.
The first statement covers the next session. Its option fill uses the
supplied raw opening premium per share. Live close marks are separate
inputs. All ledger amounts use Decimal, with fees per contract.

The [stock account](backtesting.md#equity-margin-account) starts with cash
after the signed premium and entry fee. Hedge orders submitted from that
close onward trade at subsequent eligible opens. Borrow, interest and stock
commissions are charged there once. The option neither grants margin credit
for its mark nor changes the stock routing rules.

The synthetic series mandates [exercise](https://www.optionseducation.org/optionsoverview/exercising-options)
for positive intrinsic value at the expiry close and
[assignment](https://www.optionseducation.org/referencelibrary/faq/options-assignment)
on every corresponding short. Other contracts expire worthless. Cash settlement
locks the expiry payoff. Physical settlement locks the share count and strike
cash. Revalue the pending shares at each close until delivery, with no interest
on pending cash. Delivery can coincide with expiry. Post both legs once and
charge a settlement fee only on exercise or assignment. End the replay there.
Reject unresolved hedges, cash deficits and insufficient stock loans or initial
margin at delivery. No early exercise, adjusted deliverables, portfolio margin,
exchange assignment lottery or broker-specific thresholds are modeled.

The auditor replays the stock book and reconstructs cash from each execution.
It independently prices the obligation as signed intrinsic value plus the
post-expiry move on the deliverable shares. The synthetic short call starts
with USD 15,000 and covers 100 shares at a strike of USD 100.

| Date in March 2024 | Event | Cash | Stock | NAV |
| --- | --- | ---: | ---: | ---: |
| 12 | Receive 300 premium, pay 1 fee, mark the short at −300 | 15,299 | 0 | 14,999 |
| 13 | Buy 100 shares at 100, pay 1 commission | 5,298 | 100 | 14,998 |
| 14 | Stock closes at 103 and option at 5 | 5,298 | 100 | 15,098 |
| 15 | Assigned at 110, pending +10,000 USD and −100 shares | 5,298 | 100 | 15,298 |
| 18 | Deliver the shares and pay 2 fee | 15,296 | 0 | 15,296 |
