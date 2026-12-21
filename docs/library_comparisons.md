# Reproducing the S9 comparisons

[Library decisions](library_review.md) · [Environment and results](validation.md#s9-scientific-library-and-implementation-review)

These checks compare the development implementation at `be4ec63` with
specific external packages. All inputs are synthetic. Run from a source
checkout with the existing Python 3.12 econometrics environment. The
product market example also needs the [Julia setup](economics.md#ce1).
The installs below require access to a package index. They place the
candidate wheels in separate temporary directories. The calculations
themselves run offline. These pins describe a comparison environment and
do not lock every transitive dependency.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
.venv/bin/python -m pip install --only-binary=:all: --target "$work/qe" \
    quantecon==0.13.1 numpy==2.5.3 scipy==1.18.1 numba==0.68.1 llvmlite==0.50.0
.venv/bin/python -m pip install --only-binary=:all: --target "$work/packages" \
    QuantLib==1.44.1 cvxpy==1.10.0 clarabel==0.11.1 pyblp==1.3.0 \
    numpy==2.5.3 pandas==3.0.6 scipy==1.18.1
```

## Household policy and stationary distribution

Save the block as `$work/households.py` and run
`PYTHONPATH="$work/qe" .venv/bin/python "$work/households.py"`.
The comparison fixes aggregate capital in goods and reconstructs rewards
and the transition law independently. It calls QuantEcon's
[discrete dynamic program](https://quanteconpy.readthedocs.io/en/latest/markov/ddp.html)
and the internal [CE2 Python reference](../src/qfe_infra/economics/households.py).
The latter is specific to this revision. User projects should use the
[public model interface](reference_models.md).

```python
import numpy as np
from quantecon.markov import DiscreteDP
from qfe_infra.economics.households import calibration, _reference

p = calibration()
grid = p["grids"][0]
a = np.linspace(1e-10, 12.5, 100)
z = np.array([.1, 1.])
transition = np.array([[.9, .1], [.1, .9]])
# State (i, j) has index 2*i+j. Action b sets next period's asset index.
Q = np.zeros((200, 100, 200))
for j in range(2):
    for b in range(100):
        Q[j::2, b, 2*b:2*b+2] = transition[j]
for k in (6., 7.41786, 7.41787, 13.):
    cash = (1 + .33*k**(-.67) - .05)*a[:, None] + .67*k**.33*z
    c = cash.reshape(-1, 1) - a
    R = np.log(c, out=np.full_like(c, -np.inf), where=c>0)
    result = DiscreteDP(R, Q, .96).solve(method="policy_iteration")
    pi, = result.mc.stationary_distributions
    saving, mass, _ = _reference(p, grid, k)
    gap = np.max(np.abs(pi - mass.ravel()))
    supply = a @ pi.reshape(-1, 2).sum(axis=1)
    print(k, gap, supply - k, pi[-2:].sum())
    assert np.array_equal(a[result.sigma], saving.ravel()) and gap < 1e-10
```

At four capital values the two algorithms agreed on every saving decision
(200 states per solve). Maximum absolute probability error was 1.12e−15
or less. Raising capital from 7.41786 to 7.41787 goods moved excess supply
from +0.001467 to −0.011205 goods. The probability at the upper asset
boundary moved from 11.09% to 10.92%. A discrete change in the saving rule
can reverse the sign within a tight bracket. The result supports the
fixed-price solution. Check clearing residuals and truncation separately
on the [normalized, refined grids](economics.md#ce2). This exercise supplies
no US parameter estimate.

## European prices and minimum variance

Save the next block as `$work/finance.py` and run
`PYTHONPATH="$work/packages" .venv/bin/python "$work/finance.py"`.
Use decimal annual rates, annual volatilities, model years, currency per
share and zero dividends. QuantLib takes the forward, total standard deviation
and discount factor. Portfolio variances are annual and the budget is one.

```python
from itertools import product
from math import exp, sqrt
import cvxpy as cp
import numpy as np
import pandas as pd
import QuantLib as ql
from qfe_infra.risk.optimizer import Limits, optimize
from qfe_infra.stochastic import GBM
from qfe_infra.derivatives.european import EuropeanOption, black_scholes

errors = []
for kind, r, vol, t, k in product(("call", "put"), (-.01, .05), (0., .2, .5),
                                  (1/365, 1., 5.), (50, 100, 120, 180)):
    sign = ql.Option.Call if kind == "call" else ql.Option.Put
    target = ql.blackFormula(sign, k, 100 * exp(r*t), vol * sqrt(t), exp(-r*t))
    model = GBM(spot=100, volatility=vol, measure="Q", drift=r)
    value = black_scholes(model, EuropeanOption(kind=kind, strike=k, maturity=t))
    errors.append(abs(value - target))
print(len(errors), max(errors))
assert max(errors) < 1e-10

names = list("ABC")
cov = pd.DataFrame(np.diag([.01, .02, .03]), index=names, columns=names)
labels = pd.Series(list("XXY"), index=names)
for cap in (.49, .68, .70, .82, .95):
    w = cp.Variable(3)
    qp = cp.Problem(cp.Minimize(cp.quad_form(w, cov.to_numpy())),
                    [w >= 0, cp.sum(w) == 1, cp.sum(w[:2]) <= cap, w[2] <= cap])
    qp.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    try:
        qfe = optimize(cov, sectors=labels, limits=Limits(max_sector=cap)).to_numpy()
    except ValueError as error:
        assert cap == .49 and qp.status == "infeasible" and "Infeasible sector cap" in str(error)
        print(cap, qp.status)
        continue
    assert qp.status == "optimal"
    x = min(cap, 9/11)
    exact = np.array([2*x/3, x/3, 1-x])
    gaps = [np.max(np.abs(v - exact)) for v in (qfe, w.value)]
    print(cap, *gaps)
    assert max(gaps) < 1e-5
```

The largest absolute price difference was 2.85e−14 or less. This includes
negative rates and zero volatility. The [S8 interval experiment](model_audit.md#two-reproducible-stress-tests)
asks a separate statistical question. For the allocation, first combine
the two members of sector X into one asset with variance 0.01 × 2/3.
Its optimal weight against the asset with variance 0.03 is 9/11 before
applying the cap. Maximum deviations from the analytic weights were
3.49e−6 for SLSQP and 8.83e−8 for Clarabel, both below the 1e−5 comparison
threshold. This is an absolute weight tolerance for this fixture. The
[optimizer's feasibility checks](../src/qfe_infra/risk/optimizer.py) remain
separate. Both methods rejected the infeasible cap. The comparison uses
observed groups only and deliberately bypasses the unused-level defect
in the independently specified constraints.

## Demand, marginal costs and normalized profits

```bash
PYTHONPATH="$work/packages" .venv/bin/python examples/product_market.py \
    --with-pyblp --output-dir "$work/market"
```

Inspect `pyblp.error` in the resulting `summary.json`. The
[CE15 comparison](../src/qfe_infra/economics/product_market.py#L123)
uses all 64 markets of the strong-instrument factorial design with three
products and two owners. It compares the price coefficient with the
negative of the estimated sensitivity (1.25 per USD), costs with synthetic
USD per unit and profits with unit margin times share before multiplying
by market size. The largest numerical discrepancy across these checks
was 4.76e−14 or less against a per-component limit of 1e−8. The 2025Q1
firm totals in the [accounting example](product_market.md) require additional
volume and fixed cost assumptions. The [weak and invalid instruments](../tests/test_product_market.py)
are separate rejection cases. This comparison covers homogeneous tastes.
