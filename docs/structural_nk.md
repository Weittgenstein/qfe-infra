# CE23 and CE25A · Three shocks and three quarterly observations

Can an inflation forecast improve when a structural model links current
spending, prices and the policy rate? The [example](../examples/structural_nk.py)
first runs on synthetic data. The second command uses three pinned local
US archives. Both commands need the econometrics extra. Neither downloads data.

```bash
.venv/bin/python examples/structural_nk.py
.venv/bin/python examples/structural_nk.py --root market_data --as-of 2026-12-15T05:37:00Z
```

## Economic restrictions and observations

The [model](../src/qfe_infra/economics/structural_nk.py) extends
[CE4](economics.md#ce4) using the basic forward-looking system in
[Galí's lecture notes](https://www.crei.cat/wp-content/uploads/2016/07/basic_nk_may2018.pdf).
Let x denote a consumption gap in percent and π and i quarterly inflation
and nominal rate deviations in percentage points. At each date t,

```text
σ x[t] = σ E[t] x[t+1] − i[t] + E[t] π[t+1] + r[t]
π[t]   = β E[t] π[t+1] + κ x[t] + u[t]
i[t]   = φπ π[t] + φx x[t] + m[t]
```

The natural rate r, cost shock u and rule deviation m follow separate
stationary AR(1) processes with independent Gaussian innovations. These
exclusion and covariance restrictions identify the labels. The two jump
roots must be outside the unit circle. Each driver has its own linear
response, obtained by inserting its persistence into the forward system.
A separate calculation solves all three equations backward over 412 dates.
The [tests](../tests/test_structural_nk.py) also recover the monetary path
of CE4 on matching parameters.

The observation vector adds (2, 2, 4) to 4 × (Δx, π, i) and Gaussian
measurement noise with annualized standard deviations (1, 0.25, 0.1)
percentage points. The assumed trend and means are fixed. The state
includes lagged drivers to measure growth. The
[statsmodels smoother](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.kalman_smoother.KalmanSmoother.html)
starts from their stationary joint covariance. `Solution.historical` returns
smoothed contributions by driver, including inherited initial conditions,
the residual and estimated innovations. Only the forward filter may be
used for a forecast. A dense Gaussian projection checks the likelihood and
all smoothed states independently on short samples.

```python
from dataclasses import replace
from qfe_infra.economics.structural_nk import NK, compare_forecasts

p = NK()
y = p.solve().simulate(periods=120, seed=2301)
alternative = replace(p, persistence=(.2, .4, .1))
posterior, scores = compare_forecasts(y, train=96, candidates=[p, alternative])
base = posterior.scenario(y[:96], periods=8)
surprise = posterior.scenario(y[:96], periods=8, innovation=(0., 0., .0625))
print((surprise - base)[0])
```

`fit_grid` evaluates the exact Gaussian likelihood at each declared point
and normalizes the joint log probabilities. The synthetic example includes
the generating law among three alternatives. Its posterior mass exceeds
0.999 on this sample. Recovery with a known finite set says little about
misspecification or continuous parameter identification.

## US quarterly panel

The [FRED reader](../src/qfe_infra/datasets/macro.py) checks local file
digests and bounded vintage intervals. The local edition became possible
after receipt of the last archive on 2026-12-15 at 05:36:06.755539 UTC.
Earlier local access fails. The source window ends at 2025-03-31 23:59:59 UTC.
The provider-clock exercise assigns an unknown intraday release time to
midnight in New York after its vintage date. These are retrospective
observations. The analyst did not have this local archive in 2010.

* [Real PCE](https://fred.stlouisfed.org/series/PCEC96) and the
  [PCE price index](https://fred.stlouisfed.org/series/PCEPI) enter as
  400 times the log ratio of adjacent quarterly means of monthly levels.
  Use the same vintage for both quarters, including any change of base.
* The [effective federal funds rate](https://fred.stlouisfed.org/series/FEDFUNDS)
  enters as the simple mean of three annualized monthly percentage rates.
* Freeze each observation at the first jointly available timestamp of
  all required levels. Later revisions cannot rewrite earlier rows. An
  origin is the preceding joint release, potentially inside the target
  quarter. Each predictor uses the same completed quarterly rows and
  ignores intervening partial releases.

The 35 training rows cover 2010Q2–2018Q4. The final training row was
available on the provider clock at 2019-03-02 05:00 UTC. The policy
coefficients (β, σ, κ, φπ, φx) are (0.995, 1, 0.1, 1.5, 0.125).
Both jump roots have modulus 1.132. Maximum differences from backward
induction and dense smoothed states were below 1e−14 on the training mode.
The model treats aggregate real consumption growth as trend plus the
change in the gap. It omits an effective lower bound, interest rate
smoothing, population shifts and pandemic regimes.

## What was learned about the shocks?

The primary prior places equal mass on 512 combinations. In driver order
(r, u, m), persistence alternatives are (0.5, 0.9), (0.25, 0.75),
(0.5, 0.95). Each innovation scale uses (0.025, 0.1, 0.35, 1.0)
quarterly percentage points. A separate sensitivity exercise uses
(0.2, 0.6, 0.95) and (0.01, 0.1, 0.5, 1.5) for every driver.

| Posterior mean | Natural rate | Cost push | Policy |
| --- | ---: | ---: | ---: |
| Primary persistence | 0.718 | 0.750 | 0.500 |
| Alternative persistence | 0.627 | 0.950 | 0.600 |
| Primary innovation scale | 0.042 | 0.100 | 0.966 |
| Alternative innovation scale | 0.022 | 0.100 | 0.500 |

The inverse sum of squared posterior weights is only 2.85 points for the
primary grid and 3.26 for the alternative. The Jacobian of observable
covariances at lags 0–2 with respect to inverse-hyperbolic-tangent
persistences and log scales has rank six at the primary mode. Its largest
and smallest singular values are 76.99 and 0.0443. This local check cannot
establish strong identification. The posterior mass near grid boundaries
and the change in monetary scale warrant particular caution.

A surprise of 25 annualized basis points in the rule at the next date
changes the primary mixture's expected growth, inflation and funds rate
by −0.303, −0.060 and +0.121 annualized percentage points on impact.
The realized rate responds endogenously to the other terms in the rule.
The scenario is conditional on the specification and imposed shock labels.

## Matched predictions

Both the discrete posterior and the VAR(1) coefficients are frozen at the
training cutoff. The state filter and benchmark lag update after each
release. The 24 one-step comparisons span 2019Q1–2024Q4. Intervals on MAE
differences use 2,000 circular bootstrap draws of four-quarter blocks.
Coverage counts refer to the structural model's marginal 5th–95th
percentile intervals obtained by inverting the Gaussian mixture CDF.

| Annualized percentage points | Structural MAE | VAR MAE | Paired 95% interval, structural minus VAR | Coverage |
| --- | ---: | ---: | --- | ---: |
| Real consumption growth | 6.819 | 5.743 | −0.606 to 3.046 | 20/24 |
| Inflation | 1.405 | 1.748 | −0.974 to 0.243 | 19/24 |
| Funds rate | 1.027 | 0.623 | −0.229 to 1.053 | 24/24 |

All three paired intervals include zero. The short evaluation spans
unusual macroeconomic conditions and the block intervals assume some
stability of the loss process. These results support a reproducible
conditional comparison. They leave forecast superiority unresolved.
