# Phase 56 · Independent numerical controls

Which part of a calculation did the second method actually check? Calling a
wrapper and its own backend twice gives little evidence against an algorithmic
error. [The controls](../src/qfe_infra/verification.py) use distinct formulas,
budget identities or numerical methods. Each comparison names shared inputs
and limits. These checks complement the [cycle five replications](replication.md).

## Reproduce the checks

Use the econometrics extra and run the [synthetic studies](../examples/verification.py).
The first command also works on a standalone copy of the script. The second
includes the [flagship](../examples/monetary_policy_to_execution/README.md)
from the source checkout.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python examples/verification.py
.venv/bin/python -m examples.verification --flagship
.venv/bin/python -m pytest -q tests/test_verification.py
```

Call `compare(quantity, observed, reference, ...)` with the same quantity
in the same units on both sides. Supply `unit`, `method`, `shared`,
`limitation` and an absolute `tolerance`. The comparison reports the
worst coordinate and its two values. Call `.require()` on **each**
comparison to reject a result outside tolerance. Shapes must match and
pandas axes must agree in order. The caller owns the economic mapping.
Use an exact ledger for large integer balances outside binary64 precision.

The table summarizes one local run on the prescribed inputs. The
[negative tests](../tests/test_verification.py) change one economically
meaningful aspect at a time.

| Calculation | Independent evidence | Absolute error and threshold | Defect caught |
| --- | --- | --- | --- |
| EWMA | Explicit geometric weights on the available prefix | Zero within 1e−14 squared decimal returns | Misdated variance despite unchanged final forecast |
| Two-way IV | Two QR factorizations and cluster sums | 5.08e−15 covariance error within 1e−10 | Omitting the quarter dimension |
| European put with carry | Integrate discounted payoffs and density scores | Below 3e−14 per reported unit within 1e−8 | Treating prepaid delta as spot delta |
| Minimum variance | Feasible pairwise transfer slopes | Below 2e−17 within 1e−7 annual variance per unit weight | Feasible but suboptimal portfolio |
| Quarterly HANK | Opposite nonlinear experiments versus local tangent | 3.46e−11 within 1e−6 steady output per log shock | One-period lag in response |
| Corporate equity | Cash roll-forward and direct discounting | Exact whole-dollar FCFE and PV within 1e−10 USD | Substituting earnings for cash |
| Partial fill | Event audit and independent cash budget | Exact cents | Omitted fee |
| Flagship | Statement, forecast label and trade reconstruction | Exact final cents | Altered cash flow forecast error |

## Derive the controls

### Conditional variance

Initialize the update with the first squared return. At close t its weight
is λ^t. A later squared return at j has weight (1−λ)λ^(t−j). Convolve
these terms directly on small samples. The update at close t belongs to the
next session. The first in-sample variance remains missing. All h future
conditional forecasts share the last update under this specification.
Checking only their sum misses an in-sample timing error. This replication
uses a quadratic-time convolution for clarity. Use the [recursive
implementation](../src/qfe_infra/econometrics/volatility.py) for long histories.

### Two-way cluster covariance for 2SLS

Build full design matrices X and Z, including any intercept and all exogenous
controls in both. The example has firm and quarter indicators and two rows
per firm-quarter. Use a thin QR basis U of Z to form A = U(UᵀX), then
factor A = QR. Orthogonality implies AᵀX = AᵀA, giving the coefficient and
observation-level influence vectors

```text
β = R⁻¹Qᵀy
u = y − Xβ
h[i] = R⁻¹Q[i,:]ᵀ u[i].
```

Use triangular systems in the derivation and linear solves in code.
For each partition into G clusters sum h within group g to obtain H[g].
With n rows and k fitted coefficients, the debiased contribution is

```text
V(partition) = [(n−1)/(n−k)] [G/(G−1)] Σg H[g] H[g]ᵀ
V = V(firms) + V(quarters) − V(firm × quarter).
```

Each term uses its own cluster count. The intersection can contain multiple
observations. This control uses NumPy with the same input matrices and
correction convention as [the production estimator](../src/qfe_infra/econometrics/causal.py).
It does not call linearmodels. A two-way sandwich can be indefinite.
Agreement leaves few-cluster inference, instrument strength, exclusion
and sample selection open.

### European price and Greeks

Under Q with continuous rate r and yield q, log terminal spot has mean
μ = log S + (r−q−σ²/2)T and width w = σ√T. For z = (log S[T]−μ)/w,
the log-density derivatives with respect to μ and w are z/w and
(z²−1)/w. Differentiate the density at a fixed terminal price, then
integrate over the exercise region using SciPy vector quadrature. This
avoids taking two derivatives of a kinked payoff. The gamma multiplier is
[(z²−1)/w² − z/w] / S². Rho and calendar theta also differentiate
the discount factor. The integral controls ordinary moneyness and positive
volatility and time. The error estimate is numerical, with no tail guarantee.

The production comparison passes S* = S exp(−qT) to a dividend-free formula.
Spot delta needs one factor exp(−qT), gamma needs two, and calendar theta
adds q S* Δ*. Vega and rho are per unit change. The agreement checks a
single model under flat coefficients. It establishes neither surface-wide
absence of arbitrage nor achievable hedge performance.

### Portfolio and linked accounts

Under a fixed budget and common box constraints, every feasible direction
decomposes into transfers from positive holdings to names below their caps.
For the convex cost wᵀΣw/2, the most favorable marginal transfer sells the
largest eligible component of Σw and buys the smallest eligible one.
The positive part of that spread measures a first-order violation. Apply
this test only to a positive semidefinite covariance and the stated
constraints. A binding turnover or sector constraint changes the feasible
directions.

The [household check](policy_experiment.md) shares the solved steady economy.
The [custody audit](../src/qfe_infra/investment/audit.py) and [flagship
verifier](../examples/monetary_policy_to_execution/verify.py) reconstruct
recorded events. Neither can recover queue position, identify the causal
effect of a rate change or validate a missing input. Keep those assumptions
visible in the research report.
