# Ten paths through a research system

A useful reading starts with a prediction about what should fail. Write the
identity or the timing restriction on paper, run the calculation and locate
the line where the counterexample departs from the model. Then change the
experiment. The examples use the public implementations, including their
numerical and institutional constraints. All data here are synthetic.

* **Exemplary** paths isolate a reusable design decision.
* **Research** paths depend on explicit model and calibration choices.
* **Critical** paths expose a plausible shortcut that survives a weaker check.

Use a checkout with the [econometrics, pricing, risk and tools extras](getting_started.md)
and pytest. Run each Python block separately from the project root, or execute
the [ten checks](../tests/test_teaching.py) together.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_teaching.py
```

These checks establish that the examples run and distinguish the indicated
failures. Reader proficiency, optional native builds, Julia solves and live
clients require separate evaluation. See the [architecture review](engineering_review.md)
and [replication record](replication.md) for their boundaries.

## T01 · Can two import names identify the same event?

**Exemplary.** Python caches modules by name. Running a class definition twice
creates two types even when the fields match. An event dispatcher can then
miss old events. Follow the [historical namespace](../src/quant_engine/__init__.py)
through its [import hook](../src/quant_engine/_aliases.py) to
[MarketEvent](../src/qfe_infra/event.py). After canonical initialization the
loader replaces the provisional alias in the module cache. The compatibility
cost is a narrowly scoped hook in the interpreter.

```python
from dataclasses import make_dataclass
import sys
import quant_engine.event as historical
from qfe_infra.event import MarketEvent

event = historical.MarketEvent("2024-03-04T09:30:00-05:00")
assert type(event) is MarketEvent
assert sys.modules["qfe_infra.event"] is historical
assert event.datetime.isoformat() == "2024-03-04T14:30:00+00:00"

# Counterexample
Copy = make_dataclass("MarketEvent", ["datetime"], frozen=True)
copy = Copy(event.datetime)
assert copy.datetime == event.datetime and not isinstance(copy, MarketEvent)
```

**Exercise.** Start a fresh interpreter with the import order reversed.
Inspect the module specification and compare class identity. Explain why
copying class definitions into the compatibility package would break this test.

## T02 · When does a decision change the account?

**Exemplary.** Follow the [bar loop](../src/qfe_infra/backtest.py), the
[portfolio](../src/qfe_infra/portfolio.py) and [batch interface](../src/qfe_infra/replay.py).
At the close the portfolio reserves cash. At the next open it checks the
new price and posts a fill if feasible. Only then does the position earn the
open-to-close move. Verify cash independently from the first two rows of
[the input](../src/qfe_infra/DEMO.csv). The default commission is USD 1.30
for 100 shares. The batch below uses the Python backend.

```python
from importlib.resources import files
from math import isclose
import numpy as np
from qfe_infra import Backtest, BacktestConfig
from qfe_infra.replay import ReplayBatch

config = BacktestConfig(csv_dir=files("qfe_infra"), symbol_list=("DEMO",))
equity = Backtest(config).simulate_trading().equity
assert equity.cash.iloc[1] == 100_000 and equity.reserved_cash.iloc[1] > 0
cash = 100_000 - 100*103 - 1.30
assert isclose(equity.total.iloc[2], cash + 100*104, rel_tol=0, abs_tol=1e-8)
batch = ReplayBatch(config)
orders = np.zeros((1, len(batch.sessions), 1), dtype=np.int64)
orders[0, 0, 0] = 100
ledger = batch.run(orders).ledger
np.testing.assert_allclose(ledger.nav[0], equity.total.iloc[1:], rtol=0, atol=1e-8)

# Counterexample
same_close_cash = 100_000 - 100*101 - 1.30
assert abs(same_close_cash - ledger.cash[0, 1] - 200) < 1e-8
```

**Exercise.** Repeat the fixed schedule using a trusted build of the
[C++20 kernel](../native/replay.cpp) as described in [native replay](native_replay.md).
Compare status codes, reservations, fills and commissions before timing it.
A schedule chosen in advance cannot express a strategy that adapts to partial fills.

## T03 · Does market clearing establish numerical accuracy?

**Critical.** In the annual [Aiyagari solver](../src/qfe_infra/economics/heterogeneous.py),
the endogenous grid method inverts the Euler equation at interior choices.
At the borrowing floor use an inequality. Lottery weights move probability
to adjacent asset nodes. An invariant distribution gives capital supply for
a trial interest rate. A scalar root closes the capital market.

With unit effective labor, output $K^\alpha$ and depreciation $\delta K$,
stationarity requires aggregate consumption $C=K^\alpha-\delta K$.
Recover this restriction independently of the solver's diagnostic fields.

```python
from qfe_infra.economics.heterogeneous import Savings, aiyagari, rouwenhorst

income = rouwenhorst(3, transitory_sd=0.)
coarse, fine = [aiyagari(income, Savings(points=n)) for n in (81, 161)]
for economy in (coarse, fine):
    capital = economy.assets
    consumption = (economy.mass * economy.consumption).sum()
    assert abs(consumption - (capital**.33 - .06*capital)) < 1e-8
    assert abs(economy.rate - (.33*capital**(-.67) - .06)) < 1e-8

# Counterexample
assert abs(coarse.assets - fine.assets) > .001
assert fine.diagnostics["euler_mean"] < coarse.diagnostics["euler_mean"]
```

**Exercise.** Extend the quadratic grid from 81 points and a ceiling of 80
to 121 points and a ceiling of 180, keeping the floor at zero. Derive why
the first 81 nodes coincide. Report upper-bound mass and Euler errors.
Then compare the [Julia benchmark](../src/qfe_infra/economics/julia/households.jl)
with its [Python residual and transition checks](../src/qfe_infra/economics/households.py).
Reconcile utility, income states and depreciation before comparing aggregates.
The two calibrations in the repository describe different economies.

## T04 · Why can a correct forecast conceal leakage?

**Critical.** For decimal returns with zero conditional mean, seed the
[EWMA update](../src/qfe_infra/econometrics/volatility.py) at $h_0=r_0^2$.
After close $t$, $h_t=d h_{t-1}+(1-d)r_t^2$. The variance entering session
$t$ uses $h_{t-1}$. The expected sum of the next $k$ conditional variances
is $k h_t$ under the persistence assumption. Unroll the recursion to check
both the path and the final forecast.

```python
import numpy as np
import pandas as pd
from qfe_infra.econometrics import rolling_variance, volatility

r = pd.Series([.01, -.03, .008, .04, -.018, .007])
d = .94
h = np.array([d**t * r[0]**2 + (1-d)*sum(d**(t-j)*r[j]**2 for j in range(1, t+1))
              for t in range(len(r))])
fit = volatility(r, model="ewma", steps=5, decay=d)
rolling = rolling_variance(r, min_history=2, steps=5, decay=d)
assert np.isnan(fit.conditional_variance.iloc[0])
np.testing.assert_allclose(rolling.variance, 5*h[1:], rtol=1e-12)
np.testing.assert_allclose(fit.conditional_variance.iloc[1:], h[:-1], rtol=1e-12)

# Counterexample
leaked = r.pow(2).ewm(alpha=1-d, adjust=False).mean()
assert abs(5*leaked.iloc[-1] - fit.integrated_variance) < 1e-15
assert abs(leaked.iloc[1] - h[0]) > 1e-5
```

**Exercise.** Replace the expanding history with a rolling window. Derive
the new initialization at every origin and compare the result with a
common-seed shortcut. For a different threat to inference, trace a cluster
label through the [panel IV study](claims.md) and independently partial
out the fixed effects.

## T05 · What does a risk-neutral price verify?

**Research.** For a European call without dividends, discount its terminal
payoff under the money-market measure. In normalized forward coordinates
$y=S e^{r\tau}/K$, $u=V e^{r\tau}/K$, the price solves
$u_\tau=\sigma^2 y^2 u_{yy}/2$. The [finite difference solver](../src/qfe_infra/derivatives/difference.py)
uses backward Euler half steps to damp the initial payoff kink before
Crank–Nicolson integration. Compare with the [closed form](../src/qfe_infra/derivatives/european.py)
and a separate integral over the terminal normal shock.

```python
from math import exp, pi, sqrt
from scipy.integrate import quad
from qfe_infra.derivatives import EuropeanOption, black_scholes, finite_difference
from qfe_infra.stochastic import GBM

model = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
call = EuropeanOption(kind="call", strike=100, maturity=1)
def payoff(z):
    return exp(-.05) * max(100*exp(.03 + .2*z) - 100, 0) * exp(-z*z/2) / sqrt(2*pi)

reference, _ = quad(payoff, -.15, 12, epsabs=1e-11, epsrel=1e-11)
assert abs(black_scholes(model, call) - reference) < 1e-9
price = finite_difference(model, call, space_steps=800, time_steps=128)
assert abs(price - reference) < .001

# Counterexample
coarse = finite_difference(model, call, space_steps=50, time_steps=128)
assert abs(coarse - reference) > .01
```

**Exercise.** The lower bound is the exercise threshold. Bound the omitted
upper tail using the discounted stock as a payoff envelope. Refine the
space, time and domain truncations separately. The two pricing routines
share model inputs and discounting. The integral checks their normalization.
A physical expected return would require a separate drift assumption.

## T06 · What exactly increased by 25 basis points?

**Research.** The [quarterly HANK model](../src/qfe_infra/economics/distributional.py)
maps a log innovation into an equilibrium rate through inflation and output
feedback. Fix a shock shape, invert only its amplitude on a bracket and
verify the [nonlinear solution](../src/qfe_infra/economics/policy_experiment.py).
Check the timing identity $I_0=R_1\exp(\pi_1)$ on the same solved path.
Separately sum discounted log output to check the Phillips curve recursion
and the policy rule. Both calculations condition on the solved output.
At fixed public purchases, aggregate consumption changes by the change in output.

```python
import numpy as np
from qfe_infra.economics.distributional import hank_steady, nonlinear
from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.economics.policy_experiment import group_consumption, target_rate

state = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
shape = .5**np.arange(8)
run = target_rate(state, shape, target_bp=25., period=0,
                  convention="quarterly", bracket=(0., .01))
path = run.path
gross = path.gross_real[1] * np.exp(path.inflation[1])
assert abs(10_000 * (gross - 1 - state.rules.rate) - 25) < 1e-6
r = state.rules
pi0 = r.slope * sum(r.price_discount**j * np.log(y) for j, y in enumerate(path.output))
innovation = np.log(gross / (1 + r.rate)) - r.phi_pi*pi0 - r.phi_y*np.log(path.output[0])
assert abs(innovation - run.amplitude*shape[0]) < 1e-10
groups = group_consumption(state, path, grouping="initial")
np.testing.assert_allclose(groups.change @ groups.weights, path.output-1, rtol=0, atol=1e-8)

# Counterexample
raw = nonlinear(state, .0025*shape)
assert abs(10_000 * (raw.nominal[0] - 1 - state.rules.rate) - 25) > 1
```

**Exercise.** Rank households by current wealth each period and compare
with fixed initial cohorts. Double the horizon to test truncation. For an
equity repricing question inspect the [CE5 portfolio problem](../src/qfe_infra/economics/julia/hank.jl).
Its finite lives and model period require a different economic mapping.

## T07 · Does an extra order become cash today?

**Research.** In [finite-mixture logit demand](../src/qfe_infra/economics/transmission.py),
remove infeasible products from each type's denominator before aggregation.
For a fixed feasible set the own derivative is the weighted sum of
$-\alpha_i s_{ij}(1-s_{ij})$. Changes to eligibility can be discontinuous.
Map expected demand from 20 buyers to whole orders, then follow the
[operating ledger](../src/qfe_infra/corporate/operations.py). Accounts use
whole dollars here. The coupon is a quarterly rate on opening debt. Revenue
accrues on delivery. Credit, inventory and financing affect cash separately.

```python
from dataclasses import replace
from datetime import date
from qfe_infra.economics.transmission import demand
from qfe_infra.corporate.accounting import benchmark
from qfe_infra.corporate.operations import Plan, Position, advance

def market(p):
    return demand([p, 35], [2., 2.], weights=[.45, .55], outside=[0., 0.],
                  sensitivity=[.04, .06], feasible=[[True, False], [True, True]])

share = market(30)["shares"][0]
slope = (market(30.001)["shares"][0] - market(29.999)["shares"][0]) / .002
assert abs(slope - market(30)["derivative"][0][0]) < 1e-10
account = replace(benchmark()[0], cash=90, current_assets=100, assets=180, equity=140,
                  short_debt=10, current_liabilities=10, long_debt=30)
opening = Position(account, orders=3, units=2, inventory=10)
plan = Plan(orders=round(20*share), cancellations=1, output=4, capacity=5,
            deliveries=3, price=30, unit_cost=10, overhead=4, tax=.2, coupon=.1,
            capex=12, depreciation=6, dividend=3, receivables=22, payables=12,
            refinance=15, credit_limit=16, due_next=8)
end = date(2024, 3, 31)
base = advance(opening, plan, end)
direct = (3*30 - 22) - (4*10 - 12) - 4 - 4 - 10
assert base.closing.account.operating_cash_flow == direct
assert base.fcfe == direct - 12 + 15 - 10

# Counterexample
extra = advance(opening, replace(plan, orders=plan.orders+1), end)
assert extra.closing.orders == base.closing.orders + 1
assert extra.closing.account.cash == base.closing.account.cash
```

**Exercise.** Recover interest and tax from operating income and the opening
debt. Increase deliveries while respecting physical inventory and outstanding
orders. Trace the resulting cash into the [valuation model](corporate_valuation.md).
The sales plan is an assumption. Identification of buyer sensitivity from
actual prices would require additional variation.

## T08 · What did an optimal target leave unfilled?

**Critical.** For uncorrelated annual returns and a fixed invested share
$b$, inverse variances give $w_A=b\,\sigma_B^2/(\sigma_A^2+\sigma_B^2)$.
With two names a binding upper limit clips this unconstrained optimum.
Compare with [SLSQP](../src/qfe_infra/risk/optimizer.py). Separately
[execute](../src/qfe_infra/investment/execution.py) the integer target
against finite depth. Measure shortfall against an ideal purchase at
decision marks, in cents. Reconstruct final wealth from the actual holdings.

```python
import pandas as pd
from qfe_infra.risk.optimizer import Limits, optimize
from qfe_infra.investment import Account, Intent, audit, execute

cov = pd.DataFrame([[.04, 0.], [0., .09]], index=["A", "B"], columns=["A", "B"])
weights = optimize(cov, limits=Limits(budget=.9, max_weight=.55))
assert abs(weights.A - min(.55, .9*.09/(.04+.09))) < 1e-8
book = Account(1_000_000)
close = {"A": 10000, "B": 10000}
target = {k: round(w*book.initial/close[k]) for k, w in weights.items()}
terminal = {"A": 10012, "B": 10005}
result = execute(book, Intent("REBALANCE", target), close_prices=close,
                 open_prices={"A": 10005, "B": 9998}, deadline_prices=terminal,
                 depth={"A": 30, "B": 100}, rule="optimal",
                 decision_at="2025-01-02T21:00Z", open_at="2025-01-03T14:30Z")
ledger = audit(book)
ideal = book.initial + sum(q*(terminal[k]-close[k]) for k, q in target.items())
actual = ledger["cash"] + sum(q*terminal[k] for k, q in ledger["positions"].items())
assert ideal - actual == result["shortfall"]

# Counterexample
assert ledger["positions"]["A"] == 30 < target["A"]
assert ideal - actual - result["gap"] - result["trading_cost"] == 25*12
```

**Exercise.** Perturb only the deadline price of A. The opportunity cost
should change while the fills stay fixed. Repeat for B and explain the
difference. Set `rival=2` and compare `latency_us=1` with `latency_us=8`.
Trace queue priority at the competitor's arrival after five microseconds. The
route is optimized against a forecast of depth. The example charges no
interest on cash and establishes no out-of-sample return advantage.

## T09 · Does a durable receipt authorize access?

**Exemplary.** [Evidence memory](../src/qfe_infra/evidence_memory.py) commits
to a publisher, revision, exact clocks and source bytes. Recording identical
evidence twice should leave one citation. A reader can only see a revision
that was both available by its economic cutoff and received by its access
time. A later withdrawal remains effective even if the old receipt is known.

```python
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from qfe_infra.evidence_memory import EvidenceMemory, Grant, Record

t = datetime(2024, 5, 1, tzinfo=timezone.utc)
later = t + timedelta(days=1)
fact = Record(mission_id="publisher", source_id="panel", topic="stability",
              kind="statistics", finding="support", observed_at=t,
              published_at=t, available_at=t, received_at=t)
grant = Grant(reader="analyst", sources=("publisher",), topics=("stability",), cutoff=t, as_of=t)
with TemporaryDirectory() as folder:
    path = Path(folder) / "memory.sqlite"
    memory = EvidenceMemory(path)
    pin = memory.record(fact, source=b"predeclared test result")
    reopened = EvidenceMemory(path)
    assert reopened.record(fact, source=b"predeclared test result") == pin
    assert reopened.reader(grant).resolve(pin) == (fact, b"predeclared test result")
    withdrawn = fact.model_copy(update=dict(revision=2, finding="withdrawn",
                                 published_at=later, available_at=later, received_at=later))
    reopened.record(withdrawn, source=b"invalid cluster assignment")
    assert [i.ref for i in memory.reader(grant).recall("stability").items] == [pin]

    # Counterexample
    current = grant.model_copy(update=dict(cutoff=later, as_of=later))
    assert not reopened.reader(current).recall("stability").items
    try:
        reopened.reader(current).resolve(pin)
    except ValueError as error:
        assert "not visible" in str(error)
    else:
        raise AssertionError("A withdrawn source remained accessible")
```

**Exercise.** Delay only the receipt of the withdrawal. Tabulate visible
revisions for each pair of dates by hand. Trace a crash between publication
and checkpoint in [study recovery](../src/qfe_infra/study_recovery.py).
A host can reconcile a local receipt. An unknown effect at an external broker
needs independent evidence before any retry. No inference service is involved.

## T10 · Which links support an investment claim?

**Critical.** Trace the [flagship](../examples/monetary_policy_to_execution/README.md)
from the [builder forecast](../examples/monetary_policy_to_execution/builders.py)
through [investment and delayed scoring](../examples/monetary_policy_to_execution/run.py).
The host exports a synthetic release history. Only public rows enter the
study. The date of a decision, the later entry price and the maturity of
a return label play different roles. Use an [independent ledger verifier](../examples/monetary_policy_to_execution/verify.py)
that reconstructs postings from the report. This 16-quarter run specifies
put protection and uses the reference income grid. The separate 36-quarter
attribution exercise optimizes protection and compares a CE5 snapshot with
the reference response.

```python
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.monetary_policy_to_execution import generate, run
from examples.monetary_policy_to_execution.providers import records
from examples.monetary_policy_to_execution.verify import verify

with TemporaryDirectory() as folder:
    releases = Path(folder) / "published"
    generate.export(releases, 16)
    report = run.study(records(releases / "public.jsonl"), quarters=16,
                       dynamic=True, protection="put", rule="optimal")
check = verify(report)
assert check["fills"] > 0 and check["nav_cents"] == report["final_nav"]
assert [d["training"] for d in report["decisions"]] == list(range(15))
assert len(report["scores"]) == 15 - 8

# Counterexample
damaged = deepcopy(report)
match = next(row for row in damaged["events"] if row["kind"] == "fill")
match["fee"] += 1
try:
    verify(damaged)
except ValueError as error:
    assert str(error) == "cost"
else:
    raise AssertionError("Verifier accepted an extra cent of commission")
```

**Exercise.** Replace the provider with the alternative tape and compare
decision histories. Next vary the delivery constraint in the
[structural attribution study](flagship_attribution.md). Locate the first
difference at each economic boundary. An order change can disappear at
integer rounding or a binding sales limit. Ledger reconciliation cannot
establish that markets failed to price a policy shock.
