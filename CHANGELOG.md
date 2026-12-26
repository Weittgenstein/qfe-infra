# QFE Infra release notes

The historical `v0.1.0` tag belongs to the original backtester. Record the
full Git commit ID when working from a checkout between releases.

## 0.4.0

When a central bank raises a rate by 25 basis points, which rate moves
in the model? QFE Infra 0.4.0 helps researchers and AI agents compare
methods, specify a policy experiment and check the answer against the
original question.

### Find and compare methods

Run `qfe capabilities search HANK` with the base installation. Inspect
`hank` for portfolio choice and stock repricing or `distributional_hank`
for quarterly spending responses across a changing wealth distribution.
Use `qfe capabilities evidence rate_target` for a worked example and
a suggested check. The index covers 26 selected methods and 14
conditional relationships. Search results are suggestions. An empty
result leaves coverage unknown.

### Check the economics and the calculation

- Solve for the innovation that delivers a specified nominal yield change.
  Compare initial cohorts with current wealth ranks. When transferring
  a calibration, clear the receiving economy and measure how attribution
  depends on the order of parameter changes.
- Bind a report to dated inputs, the fitted specification and numerical
  diagnostics. Check variance timing, two-way clustered IV covariance,
  option sensitivities and other results with separate calculations.
- Audit the information behind an order before examining the fill.
  Reconcile pending proceeds, dividend rights and currency translation
  without changing the settlement rules of earlier accounts.
- Resume local research calculations with durable evidence receipts and
  bounded attempts. Research, holdout evaluation and paper orders still
  require separate grants.

The source distribution includes ten advanced readings in `docs/teaching.md`
with executable examples, counterexamples and exercises. The synthetic
studies test specified mechanisms. They cannot identify historical policy
effects or establish investment performance.

### Upgrading from 0.3.0

The base requirements are unchanged. Use the matching source distribution
for examples and tests. Install the econometrics extra for the quarterly
policy study. The two-cohort HANK solve also requires Julia and its project
environment. Existing `quant_engine` imports continue to resolve to the
same implementation as `qfe_infra`.

Keep the previous environment for work bound to a source digest. A change
in package files can prevent a mission or experiment from resuming even
when its model equations have not changed. Preserve old outputs and start
a separate run for comparisons.

## 0.3.0

How does a rate change reach a firm's cash flows, and when should an
investor trade on that information? QFE Infra 0.3.0 connects household
decisions, product markets and company valuation to a portfolio that
must pay for its trades.

### From Monetary Policy to Market Execution

Run `examples/monetary_policy_to_execution/` from the source distribution.
Follow three fictional homebuilders through a policy announcement. Rebuild
what the analyst knew at each close, compare forecasts with realized cash
flows and reconcile orders, fees and settled positions. The stock study
runs offline with the base installation. Its synthetic results depend on
the simulated economy and the investor's assumptions.

### Research tools

- Reconstruct quarterly accounts from dated filings, forecast investment
  and financing needs, and value separate claims on the firm. Compare
  competing explanations of demand, margins and household spending.
- Check identification, estimation uncertainty and sensitivity to model
  assumptions. Rebuild seven dated US references locally with your own
  copies of the inputs. The package includes the builders and checks.
  Data archives and fitted US estimates stay on your host.
- Compare asset prices, forecast errors and investment outcomes separately.
  Test funding constraints, hedges and execution costs. The optional
  `specialists` extra adds QuantLib, PyBLP, CVXPY and Clarabel.
- Use the QFE Agent Harness or external clients to inspect model evidence
  and review a proposed calibration. Research, holdout evaluation and paper
  orders require separate permissions. Native client coverage remains partial.

### Upgrading from 0.2.0

Use Python 3.11 or later. Install the checked wheel by path or, once
published, run `python -m pip install --upgrade "qfe-infra==0.3.0"`.
Run `python -m pip check` and `qfe demo`. The ten-bar demo ends with
USD 100,798.70 in equity after one trade and USD 1.30 in fees.

Use `qfe_infra` for new imports. Implementations now live under this name.
Legacy `quant_engine` imports and module commands remain available, as do
legacy MCP client profiles and the original tick scanner v1 ABI. Preserve
the original environment and inputs for exact historical reproductions.

Review the following changes before comparing results across versions.

- An empty forecast set in risk replay records `ABSTAIN` and preserves
  holdings. Volatility is unavailable for an invested account on that date.
- European option Monte Carlo estimates can omit the normal confidence
  interval when too few simulated paths pay off.
- The quarterly filing workflow accounts for amendments to the prior
  quarter published on the same day before differencing cumulative amounts.

## 0.2.0

QFE Infra connects economic models, financial research and simulated trading.
Use the Python API, command line or an agent to run the same experiments on
your own data and computing resources.

### Try the release

Install with `python -m pip install "qfe-infra==0.2.0"` on Python 3.11 or
later, or install the attached wheel by local path. Run `qfe demo` to replay
ten synthetic bars. One purchase and USD 1.30 in fees leave USD 100,798.70.
The base installation needs no credentials, database, compiler or LLM.

### From monetary policy to a trading account

The source distribution includes a standalone experiment in
`examples/policy_to_portfolio/`. Trace a policy surprise through household
consumption, equity prices, a learned forecast and constrained portfolio
choices. An independent checker reconstructs the six simulated accounts.
The example states the assumptions connecting each model and uses synthetic
data throughout.

### Research and execution

- Work with release vintages, financial statements and market observations
  as they become available. Test asset pricing restrictions, forecasts and
  investment outcomes separately.
- Replay orders and reconcile fills, fees, positions and cash. The optional
  C++20 backend accelerates batches of fixed orders on shared bars. Python
  remains the default and supports adaptive strategies.
- Use the same domain tools from external agents and the local mission
  runtime. Research, holdout evaluation and paper orders require separate
  permissions. Native client coverage remains partial. This release does
  not enable live trading.

### Compatibility and distribution

Use `qfe_infra` and `qfe` for new work. Historical `quant_engine` imports
and module commands share the implementation. Migrate from
`personal-quant-engine` in a fresh environment. Preserve the original code,
inputs and dependency versions when reproducing archived results.

The wheel includes the Python packages, Julia model sources and SQL
migrations. The source distribution also contains examples, tests,
documentation and optional native sources. Verify the attached files with
`SHA256SUMS` and use `build.json` to identify the source commit. The
Apache-2.0 license covers the project's original work. Data subscriptions
and model weights remain subject to their own terms.

## 0.2.0rc1

This candidate brings quantitative finance and computational economics
into the same research workflow. You can trace a forecast from the data
available at decision time through a portfolio choice to simulated fills
and cash balances.

### Getting started

- Run `qfe demo` with Python 3.11 or later. The base installation includes
  ten synthetic bars. One purchase and USD 1.30 in fees leave USD 100,798.70.
- Use the source tree for the six-account comparison and the optional C++20
  build. The Python package includes the API, CLI, Julia sources and SQL
  migrations. Install dependencies for individual studies as needed.
- The development tree adds a standalone policy experiment with independent
  pricing and ledger checks, a guide to external agents and local missions,
  and a pull request workflow for domain tests and scientific review.
  These additions follow the original TestPyPI candidate.

### Research and execution

- Compare equilibrium and empirical pricing, forecast accuracy and investor
  welfare separately. Examples include heterogeneous households, macro
  data vintages, factor discovery and walk-forward model selection.
- Replay event-driven strategies in Python. An optional C++20 backend
  evaluates batches of fixed orders on shared bars with independent accounts.
  Opening prices, slippage and risk limits can change which orders fill.
- Grant research tools, holdout access and paper orders separately. Orders
  stay in simulation. Native LLM client verification is still incomplete.

### Compatibility and provenance

- The distribution is now `qfe-infra`. Use `qfe_infra` for new Python code.
  The `quant_engine` imports and module commands remain available. Use a
  fresh environment when migrating from `personal-quant-engine`.
- Keep the original revision, dependency versions and inputs for archived
  experiments. The v2 literature cards contain project summaries and new
  evidence digests. Earlier proposals require their original environment.
- Apache-2.0 covers the project's original work. Data subscriptions and
  weights remain under their respective terms. Contributions require DCO
  sign-off. Software citation metadata is available in `CITATION.cff`.
