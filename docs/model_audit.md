# S8 · Model and methodology audit

[Model index](models.md) · [Research evidence](research_evidence.md) · [Checks for this review](validation.md#s8-model-and-methodology-audit) · [S9 library decisions](library_review.md)

**Scope at `be4ec63`, December 21, 2026.** Can an independent researcher
change the inputs, check the calculation and defend the resulting claim?
This review covers the 80 questions in the model index and the supporting
workflows below. Each entry names the part worth keeping, a limit on its
use and a test that could change the recommendation. Entries group related
implementations. Counts describe research questions, not individual functions
or certifications of operational readiness.

**First findings.** A feasible portfolio can fail when a sector has no
members. Rare positive payoffs undermine nominal Monte Carlo coverage.
Both are reproducible on [small synthetic inputs](#two-reproducible-stress-tests).
The most consequential obstacle to reuse across projects is the coupling of
a reference fit to one historical design. The biggest obstacle to stronger
empirical claims is the available sample, particularly around exits,
filing dates and execution costs. A faster solver alone cannot resolve these issues.

## Decisions by research question

| Review | Entries | Principal question for the next check |
| --- | ---: | --- |
| [Economics and structural inference](audit/economics.md) | 17 | Are equilibrium and distributional responses stable when the grid, horizon or identification assumptions change? |
| [Econometrics, asset pricing and learning](audit/empirical.md) | 16 | Does uncertainty include selection, overlapping labels and estimated exposures? |
| [Issuers and industrial organization](audit/issuers.md) | 8 | Can a second calendar, financing policy or demand system be substituted and independently reconciled? |
| [Markets, portfolios and operations](audit/markets.md) | 14 | Can a target be funded, executed and settled under the stated information and liquidity constraints? |
| [Pricing, control and welfare](audit/pricing.md) | 11 | Where do benchmark prices, simulation intervals and executable policies diverge? |
| [LLM agents](audit/agents.md) | 9 | Can the model make the decision independently of the host's enforcement and recovery logic? |
| [Integrated studies](audit/integration.md) | 5 | Which change in an upstream assumption reaches an observable downstream outcome? |

Each entry has one primary action. **Retain** (20) preserves a useful
method in its current domain. **Validate** (25) requires stronger evidence
for a broader claim. **Extend** (19) identifies a missing capability or
correctness condition. **Reference only** (13) limits a particular use
to a benchmark or controlled illustration. **Integrate** (2) identifies
a distinct role for an external implementation. **Defer** (1) applies to
historical capacity without the required observations. No entry warrants
wholesale replacement on the evidence reviewed. A simple analytic solution
can provide the strongest available check on a more general solver.

For example, keep Merton's closed form as a control, measure tail coverage
before quoting simulation precision and restrict the GDP proxy for
consumption to a conditional welfare exercise. These are different judgments
about the algorithm, statistical evidence and economic specification.

## Coverage beyond the index

The [implementation record](roadmap.md#implementation-record) supplies the
history. Related questions share a review when they rely on the same data
or accounting assumption.

| Scope | Decision and evidence | Additional acceptance test |
| --- | --- | --- |
| Phases 1–4, daily simulation | Retain the [event loop](../src/qfe_infra/backtest.py), buy-and-hold and moving average as controls for warm-up, close decisions and next-open fills. [Gap tests](../tests/test_backtest.py) check reservations. Full fills at one open assume available liquidity. | Hold the signal fixed and perturb the next open. Reconstruct the cash reservation, rejected quantity and fee from raw prices. Use the [native comparison](native_replay.md) only for supported semantics. |
| Early performance and parameter searches | Retain [peak-relative drawdowns and sample Sharpe](../src/qfe_infra/performance.py) for descriptive work. [Tests](../tests/test_performance.py) cover undefined ratios. The [grid](../src/qfe_infra/optimisation.py) isolates runs but scores in sample. | Use the actual observation clock, cash benchmark and complete candidate family for inference. Replay a tied selection on a frozen training prefix and count failed candidates. |
| Phases 5–10 and 10.5, research inputs | Validate the [session check](../src/qfe_infra/datasets/quality.py), [export](../src/qfe_infra/datasets/export.py) and [update path](../src/qfe_infra/datasets/update.py) for each new source. [Database tests](../tests/test_datasets_postgres.py) address persistence. [Offline study tests](../tests/test_real_data_study.py) exercise the research input. A clean panel of survivors can still bias rankings. | Introduce a late split correction, a constituent exit with payment and one without a known outcome. Keep earlier memberships, signals and mature labels invariant. Reconcile raw execution prices and adjusted research returns separately. |
| Phases 11–14, 21, 24–25 | Use the [empirical review](audit/empirical.md) for causal inference, risk prices, search and learning. The [economics review](audit/economics.md) includes policy and vintage data. | Fix both the selection universe and the publication clock before comparing forecast losses. |
| Phases 15–20, 22–23, 26–28 and N1–N7 | The [pricing](audit/pricing.md) and [markets](audit/markets.md) reviews separate models, native replay, market rules and independent accounting. | Require a common ledger under identical semantics. Vary latency, funding and participation independently before attributing a cost change. |
| Phases 29–42, CE1–21, LLM1–22 | CE1–14 link to economics. [Issuer analysis](audit/issuers.md) includes CE15–17 and LLM19. The [agent review](audit/agents.md) covers LLM1–18. [Transfer checks](audit/integration.md) include CE18–21 and LLM20–22. | Keep the researcher's observations, simulator state and subsequent labels separate. Reproduce both a veto and a feasible decision under a replacement data provider. |

## Two reproducible stress tests

Run this block from an installed checkout with the risk extra. The fixtures
have no observation date. They use annual decimal variances, fractional
weights and one year of risk-neutral dynamics with no dividends. Prices
are currency units per share. The code reports the behavior of the audited
revision so a fix can change the result.

```python
import numpy as np
import pandas as pd
from qfe_infra.risk.optimizer import Limits, optimize
from qfe_infra.stochastic import GBM
from qfe_infra.derivatives.european import EuropeanOption, black_scholes, monte_carlo

names = list("ABC")
cov = pd.DataFrame(np.diag([.01, .02, .03]), index=names, columns=names)
plain = pd.Series(list("XXY"), index=names)
unused = plain.astype(pd.CategoricalDtype(list("XYZ")))
for labels in (plain, unused):
    try:
        print(optimize(cov, sectors=labels, limits=Limits(max_sector=.70)).to_list())
    except ValueError as error:
        print(error)

model = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
for strike in (100, 180):
    option = EuropeanOption(kind="call", strike=strike, maturity=1)
    price = black_scholes(model, option)
    intervals = [monte_carlo(model, option, paths=1000, seed=i).interval_95
                 for i in range(1000)]
    given = [pair for pair in intervals if pair is not None]
    print(strike, price, len(given), sum(lo <= price <= hi for lo, hi in given))
```

**Allocation.** Pool the first two assets. At fixed combined weight their
minimum-variance split is 2 to 1. Their unconstrained total is 9/11, so the
70% cap binds. The string labels gave (7/15, 7/30, 0.30) within 1e−15.
The categorical labels produced a division warning and a singular subproblem.
The [initializer](../src/qfe_infra/risk/optimizer.py#L76) divides capacity by
the member count of an empty category. Normalize unused levels before forming
constraints. Require identical results within 1e−9 on this case, keep rejecting
missing labels and check that two groups at 49% remain infeasible.

**Interval coverage.** For strikes 100 and 180, analytic prices were
10.4505835722 and 0.0286428581. Of 1,000 runs each, 953/1,000 and 703/916
reported intervals covered the price. Another 84 high-strike runs reported
no interval. A [sample standard error](../src/qfe_infra/derivatives/european.py)
can be small when very few paths contribute. Report positive path counts,
missing intervals and coverage separately. Compare a variance reduction method
with plain simulation at equal cost on a prespecified strike grid and new seeds.
Require uncertainty on the coverage estimate before claiming calibrated errors.

## Reference models and the US evidence boundary

Follow the [four existing levels](reference_models.md). Keep L0 equations,
units and solver interfaces portable. Preserve L1 literature replications and
small test economies with explicit assumptions. Limit maintained L2 work in
this cycle to selected US references. A project owns its L3 data, country,
industry, calibration, policy and accounts. No universal fitted parameter
vector follows from a general model.

* **Households.** Start with the [SCF income profile](reference_models.md#an-empirical-income-profile).
  The [archive](public_surveys.md) has 4,595 households and five implicates
  each. Preserve the survey edition, weights and availability. Treat rank
  matching and discount factors as assumptions. Estimate survey uncertainty
  with the appropriate replicate weights before reporting confidence intervals.
  An earnings transition requires separate longitudinal evidence. Test an
  untargeted wealth moment before extending a claim to wealth dynamics.
* **Macro estimates.** The [GDP fit](../src/qfe_infra/economics/reference_gdp.py#L20)
  enforces the CE14 end of 2025-03-31 23:59:59 UTC. Its history check rejects
  2025-04-01 00:00 UTC. The level assignment uses the provider prefix
  `FRED`. Distinguish an independently reproducible reference edition from
  a user's custom selection from the same provider. Pin the series, vintage
  list, transformation, prior, fit cutoff, availability and code identity.
  Refit on a second calendar and reject future releases, incompatible grids
  and stale artifacts without changing the original replay.
* **Structural responses.** The [public solver](../src/qfe_infra/economics/reference.py#L170)
  accepts custom parameters only for HANK. Priority goes to an independently
  solvable Aiyagari specification and a HANK time unit supported by household
  dynamics. Check distributional tails, market clearing and nonlinear paths
  around binding constraints before interpreting a response as quarterly US
  policy transmission. Preserve the current two-cohort model as a benchmark.

## Recommended order of work

1. Resolve the two stress cases and test terminal payoffs, usable dates and
   snapshot provenance. Failures here can invalidate an otherwise sound study.
2. Make alternative calibrations and calendars reproducible from a separate
   project. Then compare US references with held-out moments or first releases
   under a declared evaluation protocol. Reserve fresh evidence for evaluation.
3. Prioritize identification and interval coverage, financing constraints and
   empirical execution inputs according to the individual reviews. Preserve
   small exhaustive controls for solvers, market rules and agent evaluations.
4. Reuse the [existing flagship](../examples/monetary_policy_to_execution/README.md)
   as a regression test. Its [household comparison](research_evidence.md#where-did-the-structural-response-matter)
   moved three of 210 forecasts. Trace binding delivery limits before drawing
   conclusions from unchanged cash flows. Keep the
   [separate policy study](../examples/policy_to_portfolio/README.md) distinct.
   Score an analyst's unsupported claims, safe abstentions and host vetoes
   separately. Research, holdout access and paper orders retain separate grants.

These are proposed acceptance tests. The audit changes no solver, fitted
snapshot, investment rule, permission or previously reported result.
