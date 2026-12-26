# S10 · Reading and auditing the implementation

Run `python tools/architecture.py` from the checkout to enumerate every Python
module with its explicit imports, including deferred and type-only imports.
The optional argument is a path to an archived `src/qfe_infra` tree. An edge
is a syntactic dependency. Package initialization, dynamic imports, optional
availability and whether a call actually ran require separate checks.

## Follow the data

| Entry and responsibility | State and dependency boundary | Review target |
|---|---|---|
| [Backtest](../src/qfe_infra/backtest.py), config, data, event, portfolio, strategies, instruments, universe and factors | Historical bars feed decisions. Portfolio owns fills and cash. | Compare a changed next open with unchanged intent and independently reconstructed cash. |
| [Datasets](datasets.md), fundamentals and experiments | Providers own releases, storage owns versions, the study pins eligible inputs and the evaluation split. | An amendment cannot change an earlier forecast. |
| [Econometrics](../src/qfe_infra/econometrics), asset pricing, ML, learning and research | Estimators consume ordered samples, with optional statistical and learning dependencies. | Check covariance and prediction labels outside the fitted object. |
| [Economics](economics.md), corporate and [integration](integration.md) | Python owns model contracts and independent residuals. Julia owns selected equilibrium solves through the batch boundary. | Preserve source pins, units and steady-state checks. |
| [Stochastic analysis](../src/qfe_infra/stochastic.py), derivatives, control, risk, allocation and joint studies | Domain modules own drift, payoff, utility, funding and constraints. Numeric validation is shared. | Test measure, horizon and self-financing under shocks. |
| [Investment](integrated_investment.md), execution, microstructure, ticks and replay | Strategies own intent. The simulator owns future events. C++ kernels implement bounded replay and tick operations. | Use equivalent Python semantics before comparing speed. |
| [Accounts](account_integrity.md), futures, comparison, paper, mandates | The ledger posts accepted effects. Separate audit code reconstructs balances. | Preserve rejections, pending commitments and external flows. |
| [Lab, missions and QAH](llm_agents.md), isolated workers, coordination, literature and memory | Hosts own tools, permissions, clocks and durable receipts. A model proposes actions. | Test conflicts and crashes without calling a model. |
| [User projects](architecture.md#infrastructure-and-user-projects), CLI, reports and historical imports | Projects own assumptions and outputs. Legacy imports share implementation types. | Install outside the checkout. No example should teach private import paths. |

Use the [model index](models.md) to locate algorithms, [S8](model_audit.md)
for assumptions and [S9](library_review.md) for specialist comparisons.
Prefer the specialist directly for a one-off standard fit. QFE earns its
place when a dated sample, cross-model restriction or independent control
survives replacing the solver.

## Baseline and decisions

At `aa9b91e` the inventory finds 302 Python modules and 963 directed edges.
Four strongly connected groups deserve explicit review. They include local
imports, so a cycle here need not be a failure at startup.

* Config, data, events and universe membership share type checks and optional
  membership resolution. Keep the deferred import. Pulling the entire panel
  layer into the base initializer would raise the cost of a simple replay.
* Sleeve allocation calls a research-only risk budget that consumes finalized
  prior risk reports. Keep this opt-in dispatch outside paper permissions.
  The dependency back from sleeves to the study remains debt. A second policy
  should motivate a narrower interface before generalizing.
* Reference GDP and reference snapshots share model source identities.
  Keep their deferred dependency to preserve the meaning of old pins.
* Coordination, QAH and research missions share a host and specialized actions.
  Retain the boundary around effect authorization. Check recovery before
  moving these responsibilities.

Numerical input validation used to pull diffusion code into unrelated company
and economic models. [Finite scalar and array checks](../src/qfe_infra/numeric.py)
now have no domain dependency. Historic helper aliases still resolve.
The same applies to the [public table writer](../src/qfe_infra/reports.py).
45 examples used a private path. Table names are now single file stems.
An incomplete directory is never a committed run. Filesystem publication
alone cannot certify the contents.

The shared checks do not replace independent equilibrium, covariance or ledger
calculations. Retain the separate [replication controls](replication.md).
A shared backend gives weaker numerical evidence than an independent formula.

## A refactoring that follows from the mathematics

With zero conditional mean, update the variance after observing return
`r[t]` by `h[t] = d h[t-1] + (1-d) r[t]^2`, initialized at the first squared
return. The variance entering session t is the previous update. The next k
conditional forecasts at a fixed origin each equal h[t], giving k h[t] for
integrated variance. Expanding origins share the same initialization.
[One forward pass](../src/qfe_infra/econometrics/volatility.py) replaces
quadratic prefix refitting. A sliding window changes the seed and GARCH
re-estimates parameters. Both keep their original paths.

A local Python 3.12.3 timing used 1,000 business days from 2010-01-01,
NumPy default_rng(4) normal returns with standard deviation 0.01,
50 observations of warm-up and five forecast steps. With one OpenBLAS thread
and one warm-up, the median of five calls fell from 0.712 s to 0.0040 s.
This is a local comparison for the expanding EWMA only. Test each origin
against a separate fit and vary horizon and future rows
[before drawing conclusions](../tests/test_econometrics_time.py).
