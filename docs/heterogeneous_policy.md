# CE24 · Monetary news and households with locked retirement balances

How does an announced rate increase affect spending when households cannot
draw freely on retirement assets? The [quarterly HANK model](../src/qfe_infra/economics/distributional.py)
uses the [CE22](heterogeneous.md) household solver with persistent income
and a distribution that changes over time. The [two-cohort model](economics.md#ce5)
remains a separate benchmark for portfolio choice and repricing.

## Reproduce a conditional policy response

Run the [synthetic comparison](../examples/distributional.py) with the
econometrics extra. All monetary innovations below are quarterly log
changes to the policy rule. Public spending is measured in units of
steady quarterly output.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/distributional.py
```

```python
import numpy as np
from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.economics.distributional import hank_steady, nonlinear, sequence_jacobian

state = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
news = .0001 * .5**np.arange(12)
jac = sequence_jacobian(state, 12)
path = nonlinear(state, news)
print(jac.response(news)[0], path.output[0] - 1, path.diagnostics)
```

A +0.0001 innovation followed by geometric decay reduced impact output by
0.00007458 in the linear solution and 0.00007458 to the same precision in
the nonlinear solution. At +0.01 the changes were −0.007458 and −0.007474.
Up to 0.90% of household mass changed borrowing-constraint status relative
to steady policy at the same nodes. This is a conditional experiment under
perfect foresight of the aggregate shock sequence.

## Economic closure

Steady output is one. Mean efficiency z is one. Each household chooses
liquid savings b after observing current income and earns the gross real
return R on inherited liquid assets a. Every quarter a fund locks a
contribution dHz based on *potential* earnings and releases fraction d
of each account h. Its coupon is the baseline net real rate r. H denotes
the target aggregate retirement balance. The household budget is

```text
c + b = R a + (Y − tax − d H) z + (d + r) h
h'    = (1 − d) h + d H z
```

The retirement claim is mandatory and cannot be pledged or traded.
The fund transition is a lottery over neighboring pension nodes, preserving
conditional means and adding numerical variance. Population efficiency
keeps its invariant marginal, hence contributions replace principal payouts.
The fiscal authority issues constant liquid debt B, pays pension coupons
and levies taxes proportional to efficiency. Its aggregate tax is
G + (R − 1) B + r H. Liquid demand must equal B each quarter. Summing
household budgets then gives C + G = Y. The solver checks both markets.

Households maximize discounted CRRA utility with coefficient 2 in the
reference case. The stationary solver chooses the discount factor that
clears liquid debt at the assumed rate. Mean cash MPC measures the response
to an additional transitory unit of resources at fixed prices and future
income, including the unit response at the borrowing limit. This quantity
differs from the aggregate consumption response to monetary policy.

The price block is a forward Phillips curve in log output and log inflation.
The monetary rule and realized returns satisfy

```text
π[t] = κ log(Y[t]) + βp π[t+1]
log(I[t] / (1+r)) = φπ π[t] + φy log(Y[t]) + m[t]
R[t] = I[t−1] exp(−π[t])
```

The initial posted gross nominal rate is 1 + r. Terminal inflation is zero.
The last posted rate enters next-period consumption and the tax budget
before continuation prices revert to steady levels. The terminal distribution
can still differ from its stationary law. The study reports that L1 distance
and compares two horizons. Clearing applies through the last decision date.
This price block abstracts from capital formation, firm entry, a separate
labor supply choice, and a lower bound on nominal rates.

## Independent numerical checks

The [sequence-space approach](https://doi.org/10.3982/ECTA17434)
motivates differentiation of the equilibrium system. Here the code
propagates marginal utility backward through the piecewise-linear saving
interpolant, then differentiates the mass lottery forward. Each basis
shock gives one column of the liquid demand Jacobian. A linear solve
eliminates output. At a binding constraint the local method fixes the
policy, and at an interior knot it takes the right derivative.
The nonlinear calculation solves the level problem with SciPy and allows
constraint switches. [Tests](../tests/test_distributional.py) reconstruct
fiscal, pension and household budgets, compare cash MPCs to perturbations
and check current, anticipated, fiscal and mixed shocks.

The synthetic reference has a 0.5% quarterly real rate, B = 1.5, H = 2,
d = 0.04, G = 0.15, βp = 0.99, φπ = 1.5 and φy = 0.125. Household efficiency
has three states, persistence 0.94 and unconditional log dispersion 0.35.

| Liquid × pension nodes | Quarters | κ | Fitted discount | Cash MPC | Impact output derivative | Build seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 81 × 5 | 12 | 0.05 | 0.979077 | 0.21360 | −0.74580 | 0.40 |
| 81 × 9 | 12 | 0.05 | 0.979178 | 0.21397 | −0.74586 | 0.85 |
| 161 × 5 | 12 | 0.05 | 0.979191 | 0.21286 | −0.74620 | 0.80 |
| 81 × 5 | 12 | 0.10 | 0.979077 | 0.21360 | −0.68909 | 0.37 |
| 81 × 5 | 24 | 0.05 | 0.979077 | 0.21360 | −0.74030 | 0.47 |

Across the five cases the maximum absolute derivative difference from
opposite nonlinear paths of size 1e−5 was below 6e−11. The equilibrium
Jacobian condition number rose from 17.2 to 42.8 when doubling the horizon.
Timings include the steady fit and both policy Jacobians on the local
Linux host with Python 3.12.3, SciPy 1.18.1 and one BLAS thread.

Doubling the Phillips slope leaves every steady household moment unchanged
while moving the response. Even a perfect steady fit leaves policy dynamics
unidentified. The [New York Fed estimation study](https://www.newyorkfed.org/research/staff_reports/sr1071.html)
provides a reference for richer inference. This implementation fits a
scalar discount factor, with no high-dimensional posterior. Rebuilding
the household and Jacobian blocks for many draws would require repeated
solves, and inference on policy parameters also needs dynamic observations,
a measurement model and separate shock restrictions.
