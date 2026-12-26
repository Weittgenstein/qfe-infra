# QFE Infra · Architecture decisions

[Project boundaries](#infrastructure-and-user-projects) · [What runs today](#what-runs-today) · [Languages](#languages-and-dependencies) · [Target design](#target-design) · [Roadmap](roadmap.md)

## Infrastructure and user projects

[QFE Infra](../README.md) is self-hosted infrastructure for quantitative finance
and economics. Researchers, developers and institutions run it on their own
resources. The project maintains executable models, reference calibrations and
experiments that test how one model's outputs enter another. Each user decides
which assumptions, data and rules apply to a particular study or account.

| Area | QFE Infra provides | The user or institution controls |
| --- | --- | --- |
| Data | [Provider adapters](real_data.md), dated inputs, [schema migrations and snapshots](datasets.md) | Data access, subscriptions, credentials, PostgreSQL instance, roles and backups |
| Research | Factor definitions, model equations, estimators, solvers, diagnostics and reproducible examples | Hypotheses, sample and vintage choices, private code, fitted parameters and research outputs |
| Investment | [Risk and allocation methods](risk.md), execution simulation and [paper account checks](paper_accounts.md) | Mandate, risk limits, strategy, capital, account records and who may act |
| Computing | [CPU replay](../README.md#quickstart) and optional [Julia and C++ modules](#languages-and-dependencies) | Machines, storage and any additional computing resources |
| LLM agents | [Research tools and a local mission runtime](llm_agents.md) | Model weights or service access, private prompts, budgets and permissions |

The [base installation](getting_started.md) runs an offline synthetic replay.
The [standalone policy project](../examples/policy_to_portfolio/README.md)
illustrates how to combine published interfaces in a separate directory.
QFE Infra supplies the household benchmark, investment solver and account
engine. The example owns the survey design, pricing assumption and explicit
mapping from isolated economic shocks to simulated trading sessions.
An [external strategy](extensions.md) can supply its own data and components
through the [Python contracts](migration.md#extension-contracts). Document the inputs, time conventions and tests for each
extension. Distinguish [tested integrations](validation.md) from
interfaces that users can extend. For example, the [Alpaca adapter](external_paper.md)
only reads a paper account and an existing order. Its tests used offline responses.

### Reference models and research projects

QFE Infra maintains reusable economic mechanisms, executable implementations
and independent checks. A reference model is one documented instance of a
specification. A benchmark calibration can ship with the code. A selected
empirical fit has its own vintage, diagnostics and distribution terms. A
researcher can reproduce either, change assumptions or estimate a new model.
The researcher controls operational updates and any account that uses the result.

The [four levels](us_editions.md) describe who owns the design and what
can be reused. L0 is a model specification, L1 a reproducible benchmark,
L2 a separately versioned reference with a defined population, sample
and availability date, and L3 a user project. A level says nothing about
predictive quality. An L2 fit can fail an untargeted check. The
[installed transfer example](replication.md) pins the parent edition
and maintains separate records for the user's fit and study.

The flagship is a research project maintained alongside the library. It owns
the simulated economy, industry definitions, mappings to financial statements,
investment mandate and experimental design. It uses the installed public API.
Other industries can provide different operating models without changing the
library. Promote a mechanism to the library when its assumptions, inputs and
independent test have meaning outside the example. A new national market or
industry does not entail a commitment to maintain its forecasts.

The [homebuilder study](../examples/monetary_policy_to_execution/README.md)
and the [subscription example](../examples/monetary_policy_to_execution/subscriptions.py)
illustrate that boundary. A study supplies its release calendar, public
records, operating assumptions and instruments. Both studies call the same
forecasting and investment code. The subscription example changes the
revenue model while retaining three stocks, a quarterly clock and a USD
account. Extending those conventions calls for further checks.

### Model definitions, estimates and state

The [model index](models.md) connects each family to its implementation
and checks. See [what changes with new data](models.md#what-changes-when-new-data-arrive)
before updating a calibration, fit or state.

- **Definitions and reference calibrations ship with the methods.** The lookback
  and lag in [MOM_252_21](../src/qfe_infra/factors/builtin.py) define the factor.
  Its portfolio weight belongs to a strategy. The [HANK benchmark](economics.md#ce5)
  includes household preferences, a policy rule and equilibrium checks. Its
  teaching calibration makes no claim about a particular country's policy effects.
- **Estimates belong to a dated study.** Keep private fits, trained weights and
  checkpoints with the user by default. If a study publishes a model snapshot,
  version it separately from the software. Record the model revision, input
  vintages, availability cutoff, sample, estimation method, uncertainty and
  diagnostics. Check redistribution rights before sharing it.
- **Distinguish estimation, solving and state updates.** [CE14](empirical_validation.md#冻结和共同评分日历)
  freezes the training posterior weights and updates filtered states as GDP
  arrives. Re-estimation would recompute the posterior. Changing a policy
  rule may require solving the equilibrium again. In [walk-forward ML](ml.md),
  a fixed specification can produce a new fitted pipeline on each scheduled
  refit using only mature labels. Preserve earlier fits and decisions for replay.

### Independent checks across models

The [worked comparison](research_evidence.md#pricing-and-investor-welfare)
rebuilds three scores from the same exported paths and decisions.

When combining models, state what was observed, estimated or assumed, when it
was available, and which conclusion the next test can support. In
[Phase 18C](joint.md#18c--结构情景与同一投资者), mapping productivity shocks to
consumption risk is a scenario assumption. Check equilibrium conditions, pricing
errors on held-out assets, forecasts under the physical measure P and welfare
after costs separately. [Risk-neutral pricing under Q and execution quality](#model-responsibilities)
also require their own tests.

For human and LLM proposals, keep the evidence and the decision rule available
for independent review. In the [preregistered factor task](llm_agents.md#llm6),
the host recomputes the test over the declared family and can reject an unsupported
verdict or report insufficient evidence. Replaying a result establishes
reproducibility. Its economic interpretation still depends on identification,
sample coverage and model assumptions. Research, holdout evaluation and paper
orders each require separate authorization.

### From observations to a settled account

1. The host retains the archive. Each analyst receives an [immutable view](integration.md)
   at the decision cutoff. Inputs carry units, reference periods, publication
   and receipt times. The [model catalog](reference_models.md) distinguishes
   solved equilibria from estimates and filter updates. A digest permits a
   comparison with a trusted copy. The host controls access to that copy.
2. A project translates [household demand](transmission.md) into operating
   plans. The library rolls orders, inventory, credit and cash forward.
   Forecast statements have a distinct type. Score each forecast against
   the first accessible disclosure. Estimate the distribution of returns
   using only completed holding periods.
3. [Investment decisions](integrated_investment.md) use physical scenarios
   for utility and risk. Option premiums use a separate pricing measure.
   The account accepts explicit intents, reserves cash and records execution
   reports once. The venue supplies the fills. A second ledger reconstruction
   checks the resulting positions and cash without matching the orders again.
4. [Research tools](integrated_agents.md) expose the same dated evidence to
   the local harness and an external MCP client. The optional paper exercise
   has a separate account and a separate grant. Its trades cannot modify
   the portfolio under review.

## What runs today

The [qfe-infra distribution](../pyproject.toml) exposes the [qfe_infra API](../src/qfe_infra/)
and the `qfe` command. The [implementation](backtesting.md#code-map) follows
the import hierarchy under `src/qfe_infra/`. The checkout directory can have
any name. [Historical imports](../src/quant_engine/_aliases.py) resolve to
the same modules and classes. Importing `qfe_infra` alone requires no alias
finder. See [migration and replay](publishing.md#project-identity).

Keep shared contracts such as events, configuration and instrument identities
at their established paths. The top-level mission modules coordinate research,
portfolio and paper operations across packages. Their imports also appear in
client programs and saved objects. Keep these paths stable during S7. Place
new domain implementations in the relevant subpackage and expose only the
interfaces needed by other domains.

The Python package combines vectorized equity research with a synchronous daily
replay loop. The two paths share market observations, calendars and security
eligibility. They serve different purposes. Research can compare many hypotheses
at once. Replay books one strategy's actual fills, fees, cash and positions in
each account. A comparison creates independent accounts on matched dates.

The daily equity workflow illustrates these boundaries.

```mermaid
flowchart LR
    A[Daily bars and actions] --> C[Point-in-time panel]
    B[Quarterly filings] --> C
    C --> D[Factor research]
    D --> E[Walk-forward forecasts]
    D --> F[Portfolio targets]
    E --> F
    F --> G[Order and fill replay]
    G --> H[Risk attribution and reconciliation]
```

| Boundary | Current implementation | Invariant to preserve |
| --- | --- | --- |
| Sources → panel | [Daily data](datasets.md), [membership](universe.md), [filings](fundamentals.md) | Raw execution prices stay separate from adjusted histories. Dated records cannot affect earlier signals. |
| Panel → features | [Factor engine](factors.md) | Keep the full session grid through rolling calculations. Apply eligibility before cross-sectional transforms. |
| Features → research | [Labels](../src/qfe_infra/research/labels.py), [ML datasets](ml.md) | Align by UTC session and symbol. Purge crossing labels and separate unlabeled prediction inputs. |
| Forecasts → targets | [Walk-forward models](../src/qfe_infra/ml/rolling.py), [allocation](allocation.md), [risk](risk.md) | Fit only on mature data. At a rebalance use the actual marked account to constrain turnover. |
| Instruments → replay | [Dated terms](backtesting.md#dated-instruments) | Resolve terms by stable ID before matching. The equity cash account rejects futures. |
| Futures → clearing inputs | [Venue sessions and settlement versions](backtesting.md#futures-sessions) | Freeze terms and margin at the venue open. Select each mark by contract, clearing date and cutoff. Keep selection separate from execution. |
| Dated par quotes → USD curve | [Explicit coupon schedules](derivatives.md#curves-and-forwards) | Require same-day observations, visible revisions and positive discounts. Keep contractual carry separate from daily clearing. |
| Model → European claim | [Constant-coefficient stock dynamics](derivatives.md) | Require Q and a money-market numeraire. Keep model values separate from market quotes and account marks. |
| Dated option quotes → Q calibration | [European strike holdout](derivatives.md#dated-european-surface) | Validate static bounds on the visible chain. Exclude both sides of held-out strikes from initialization and estimation. |
| Targets → fills | [Backtest](../src/qfe_infra/backtest.py), [execution](../src/qfe_infra/execution.py) | An omitted symbol requests no action. Zero requests an exit. A close decision can fill only at a later open. |
| Ledger → evidence | [Account checks](../src/qfe_infra/comparison/audit.py), [risk attribution](../src/qfe_infra/risk/study.py) | Reconcile positions, cash and P&L against source bars and transactions. Keep target and realized risk distinct. |

[Market and economic data](real_data.md) enter research through dated facts.
Keep stable security IDs separate from provider tickers. Join financial statements
and share counts to raw prices on compatible split bases. Macro observation dates,
release instants, provider availability and local receipt have different meanings.
Provider requests and archive reads stay outside the simulation loop.

[Econometrics](econometrics.md) is a shared research library. Its estimators
consume explicitly aligned, dated samples and return inference and diagnostics.
In the factor study, fixed effects describe the training sample. A separate
pooled fit produces frozen out-of-sample predictions. Evaluation uses a common
loss calendar. Neither research fit automatically becomes an execution signal.
Causal designs require separate identifying assumptions.

[Empirical asset pricing](asset_pricing.md) takes one-period excess returns and
realized factors on the same calendar. A characteristic is an input to constructing
a portfolio. It has no implied factor return. The two-pass estimator keys exposures
by formation close and risk prices by realization date. During evaluation, betas
can update while the premium model stays frozen. The SDF uses the training factor
means even on subsequent dates. Its Euler products require realized returns.
This research path shares HAC and GMM estimators with econometrics and produces
offline tables. It neither submits orders nor supplies a risk-neutral measure.

The [monthly pricing study](empirical_pricing.md) reuses the two-pass
estimator on a separate portfolio calendar. Reconstruct size and value from
six legs and audit annual buy-and-hold returns before estimating risk prices
on 25 size and value portfolios. Predict 49 industries out of sample, with
the last input month separated from the target by a declared reporting gap.
Retain missing months in estimation windows and block resampling. One archive
vintage cannot establish the original monthly releases. Keep the diagnostic
daily file separate from the monthly estimator and the daily account engine.

The [experiment registry](experiments.md) persists a declared family before
evaluating any candidate. It uses SQLite for local transactions and Parquet
for the reusable input prefix and daily statistics. This lets an offline study
run without a PostgreSQL service. PostgreSQL remains the market data store.
The archive contains the split calendar but no panel observations beyond the
validation close. Trials use the existing factor and label engines. Retries
and replays append attempts, with the first outcome as the permanent reference.

The [local lab.v1 contract](llm_agents.md#本地研究工具) exposes a synthetic subset
of those operations. The host binds permissions and budgets to a mission.
Both CLIs and the local MCP adapter use the same declaration and registry. The tool journal records
request events and logical actions separately. The registry fixes each
batch's trial numbers and links attempts transactionally. After a lost
response the same key recovers completed work, including failed trials.
The journal can reconstruct the tool result from those attempts. Access
controls apply at the tool boundary. External processes with filesystem
access need separate isolation.

[Factor discovery](experiments.md) compiles a restricted expression grammar into
ordinary factors. The seeded generator has no access to market data or scores.
Screening uses mature training labels and measures incremental rank information
relative to a fixed baseline. Joint block tests retain every original proposal,
including those excluded from the predictive model. Validation selects features
again at each refit and compares paired forecasts using the archived prefix.
The separate holdout step verifies the frozen decision against the full panel,
refits coefficients and reconciles two accounts without revising the validation winner.

[Fixed-family reliability](reliability.md) binds a separate protocol to the same
registry. The protocol fixes an ordered set, a common return horizon, a maturity
schedule and two null simulations. It rejects missing trials and separates
retrospective symmetric splits from trailing-window selection. The registry
pins the first complete validation report and verifies references on reuse.
A report grants no access to the discovery holdout.

[Economic research](economics.md) reconstructs the provider information set at
each effective update. Monthly observations feed a one-sided dynamic factor.
An expanding quarterly bridge and mean benchmark use the same mature initial
publications. The release log and training table support independent refits.
Scoring joins later outcomes separately. The model is a P forecast with a
fixed filtering rule. Its states can be sampled at the prior close for
announcement studies. An announcement surprise requires an exact release
time and a pre-release expectation.

Firm margins reuse the filing audit and keep optional SEC cost fields in
the accession trace. Holdings have their own versioned inputs. A supply
instrument and a policy surprise each need an explicit identification
argument. The binary adverse-selection example models beliefs and quotes
without interacting with account execution or a limit order book.

## Languages and dependencies

Python is the public entry point. The [daily replay](backtesting.md#event-timing-and-execution)
and Python-only studies run independently of Julia and native builds.
[Computational economics](roadmap.md#computational-economics-with-julia)
uses Julia for selected solvers. The optional [C++20 scanner](ticks.md)
checks batches of tick headers. A separate [C++20 replay kernel](native_replay.md#n5)
simulates fixed instructions for cash accounts. Each [workflow](workflows.md) documents its
[resource requirements](configuration.md).

| Language | Responsibility | Reason for the boundary |
| --- | --- | --- |
| Python | Data and vintage selection, econometrics, ML, experiment orchestration, local tools and client adapters, reference calculations, execution rules, ledger checks and offline reports. Durable mission runtime. | Keep one definition of the information set and one way to audit an account. |
| Julia | Structural macroeconomics, household and equilibrium solvers, continuous-time stochastic control and mean field games | Reuse economic model implementations and sparse numerical methods. Compare solvers on the same economic problem. |
| C++20 | Optional kernels for order books, matching, event scheduling and other measured bottlenecks | Require a benchmark and agreement with the reference implementation before adopting a native path. |

### Library reuse

Prefer mature libraries for standard algorithms. For example, the shared
[IV estimator](../src/qfe_infra/econometrics/causal.py) checks sample
alignment and rank, calls `linearmodels.iv.IV2SLS` and returns named diagnostics.
The [investor demand study](../src/qfe_infra/economics/demand.py) reuses that
estimator to build a new capability. It selects dated holdings, defines fixed
effects and records the researcher's identification argument. An
[independent calculation](../tests/test_demand.py) checks the slope.

| Decision | When to use it |
| --- | --- |
| Call a public API directly | A standard operation such as a sparse linear solve already has the required semantics. |
| Add a small adapter | A specialist solver needs explicit units, timing, constraints, convergence checks or a common output for comparison. Keep library-specific objects inside the adapter. |
| Implement a reference calculation | An analytic solution, independent formula or small numerical benchmark can expose mistakes in a critical result. Two wrappers around one solver provide limited evidence. |
| Develop project logic | Specify the economic problem, information available at each decision, equilibrium conditions, scenario construction and translation into orders and reconciled accounts. |

Evaluate assumptions, numerical accuracy, maintenance, license and version
compatibility before adopting a dependency. Prefer documented extension points.
Copying code or maintaining a fork needs a concrete gap, provenance,
[redistribution review](publishing.md#scope-and-provenance) and a plan to track
upstream changes. Recheck reference results when upgrading a solver.

The [corporate finance library assessment](corporate_finance.md#library-choices)
applies these criteria to filing validation, forecasts, valuation and industrial
organization. Keep specialist dependencies optional. Record which library
produced an estimate and which independent calculation checked it.
The [S9 review](library_review.md) records decisions across model families
and [four numerical comparisons](library_comparisons.md) on synthetic inputs.

The optional `specialists` extra groups [dated pricing](professional_pricing.md),
[constrained funding](professional_portfolios.md) and
[random-coefficient demand](professional_io.md) backends. Their tests
compare prices, cash balances and substitution patterns against
independent calculations. The Python replay and model catalog retain
their base dependencies.

### Python and Julia process boundary

Start with one Julia subprocess per batch of solves. Python selects the dated
input snapshot and launches an explicit [Julia project](https://pkgdocs.julialang.org/v1/environments/).
Keep its `Project.toml` and resolved `Manifest.toml` with the research application.
Separate environment setup from offline execution. A missing Julia runtime
should affect only a command that requests it.

1. **Python prepares a batch.** Use a versioned JSON manifest with a request ID
   and keyed tables. Declare the model, parameters and units, time step, grids,
   constraints, solver tolerances and seed when relevant. Include input hashes,
   the cutoff and source vintages for observed data. CE1 embeds a small keyed table in JSON. Use CSV for other small
   fixtures and use Parquet for large tables.
2. **Julia solves the model.** Return the request ID, solver status, residuals,
   iteration counts and labeled estimates, policies, distributions or scenarios
   as applicable. Record the code revision, runtime and package versions.
   Distinguish probability masses from densities and model time from trading sessions.
3. **Python verifies the results.** Check the schema, keys, units, finite values,
   convergence and economic invariants. Record failures and reject partial or
   mismatched output. Only validated results can enter a study. Trading still
   goes through the existing forecast, decision and execution rules.

Measure startup, compilation, data transfer and repeated solves separately.
Consider in-process bindings only if the measurements justify the extra coupling.
Keep language crossings outside the per-event replay loop.

## Target design

The design below includes working components and proposed interfaces. Keep existing
modules and migrate incrementally. Introduce each abstraction with a working use case
and parity tests. A proposed name here does not imply an importable API.

### Persistent accounts and research evidence

The [second cycle](roadmap.md#phase-23-acceptance) tests QFE Infra on dated
market histories. Extend existing modules through versioned data contracts.
Python owns the information clock, orchestration and independent account checks.
Julia extends the structural models to firms, demand systems and policy transmission.
Benchmark before moving a measured bottleneck to C++20.

| Owner | Durable state | Boundary |
| --- | --- | --- |
| Data and universe | Security identity, dated facts, raw quotes, terms and corrections | Record availability separately from economic effect. Preserve raw precision through settlement. |
| Paper account | Cash, positions, valuations, orders, event cursor and stop state | Survives worker loss and changes of mandate. Monitoring and protective cancellation remain available without a model. |
| Host | Time-limited permission for a particular account and task, order and exposure limits | Reject expired and superseded authority. A new task cannot inherit a predecessor's permission. |
| Researcher, rule or QAH mission | Objective, budget, decision evidence and proposals | Observe a committed prefix. Only the execution owner may turn approved proposals into fills. |
| Experiment registry | Hypotheses, sample and source versions, trials including failures, frozen selection and replay evidence | Link model and code versions, tool receipts and audits by content hash. Keep the holdout under separate authorization. |

[Phase 23](account_integrity.md) verifies three accounts against the same dated
inputs. Preserve the original decimal strings through input validation. The
persistent account uses integer units of 10⁻¹² USD for cash and prices,
including amounts beyond a signed 64-bit integer. The research reference uses
exact decimal arithmetic. The existing daily engine retains its float interface
with explicit absolute error checks. Stable security identity and membership
are resolved from the versions visible on each date.

[Phase 26](capacity.md) freezes target shares before applying assumed ADV
limits or dated stock loan terms. It feeds adverse opening prices to the
existing margin account and checks the ledger against a decision-price
portfolio. Timing and unfilled opportunity costs remain signed. Missing
loan terms block the short and leave the dated capacity estimate unavailable.

The short [Phase 22](paper.md) exercise binds one account to one mission.
A persistent account needs its own ledger and protection across days, including
days without a decision maker. A task may be replaced while price and corporate
action processing continues. An account stop latches independently of task expiry.
Use an atomic local transaction when the simulator and account share storage.
An external broker still needs the separate order intent, lookup and recovery
protocol. Local replay alone cannot validate a network adapter.

[Phase 28](paper_supervision.md) persists the supervisor cadence in the v2
journal. Check expiry and missed intervals inside each transaction before
matching. Renewal rotates the host grant without replenishing the order budget.
Recovery requires an independently held latest checksum and removes authority
before publication. A separate [paper-only adapter](external_paper.md) compares
external confirmations with host expectations. It cannot write to either ledger.

Treat the [Phase 13 registry](experiments.md) as the authority for selection.
Add evidence from data lineage, order journals and scored agent decisions to it
by reference. Keep separate results for scientific replication, policy compliance,
paper execution and operational recovery. Never infer investment efficacy from
control-flow tests or selected survivors.

### Agents and LLM agents

Human researchers and LLM agents are both intended users of QFE Infra. Keep
the actor in an economic experiment distinct from the software running it.

| Term | Meaning in this project | Example |
| --- | --- | --- |
| Agent | A decision maker in an economic model or simulation | Household, investor or market maker |
| RL agent | An agent whose policy is learned by reinforcement learning | A simulated trader learning an execution policy |
| LLM agent | A language model acting through tools under a task contract | A researcher proposing and evaluating hypotheses |
| Multi-agent system | Interacting economic or simulated agents | A market with competing dealers in Phase 20–21 |
| Multi-LLM-agent system | Multiple LLM agents coordinating work | A researcher and an independent reviewer in LLM9 |

An LLM agent can run a simulation of many agents. If it also participates as
a trader, give that role only the trader's observations and admissible actions.
Keep research access, simulator state and withheld outcomes outside that role.

<a id="external-integration-and-the-quant-agent-harness"></a>

### External integration and the QFE Agent Harness

The [LLM roadmap](roadmap.md#llm-agent-engineering) has two independent consumers
of one set of domain operations. Both can work without the other.

```mermaid
flowchart TD
    H[Human researcher] --> C[CLI and Python API]
    E[Codex, Claude Code, Antigravity] --> T[MCP and CLI adapters]
    H --> Q[QFE Agent Harness]
    E -->|Submit or inspect a mission| Q
    Q -->|Typed tools| D[Validated domain operations]
    T --> D
    C --> D
    D --> R[Data, models, experiment registry and evidence]
    D --> P[Portfolio constraints and independent risk checks]
    P --> B[Paper execution and reconciliation]
```

- **QFE Infra.** The CLI, Python API and versioned tools share domain logic for data
  cutoffs, label maturity, experiment integrity, portfolio constraints and
  account checks. Keep existing workflows independent of model credentials,
  MCP servers and harness installations.
- **External harnesses.** [Generated workspaces](llm_agents.md#外部客户端) for
  Codex, Claude Code and Antigravity (`agy`) share one skill and a synthetic
  task accessible via CLI and MCP stdio. The server binds the protocol version
  and operation before authorization. A workspace keeps settings separate.
  Restrict access to files and processes independently. Conversation history
  belongs to the client. The experiment registry preserves the evidence. [LLM5](llm_agents.md#llm5) binds a
  separate stdio service to one host-created mission. Its client can reconnect
  without receiving general access to the worker or the research directory.
- **QFE Agent Harness (QAH).** The [LLM3 loop](llm_agents.md#llm3) runs in
  a local Python worker. The project owns model dispatch, the observation and action loop,
  planning, context, memory, scheduling, durable state, permissions, budgets,
  traces and evaluation. Its unit of work is a mission with a verifiable
  stopping condition. It can progress without an attached chat client.

This is a deliberate boundary for [library reuse](#library-reuse). Use public
model and protocol SDKs, storage, isolation and telemetry libraries. Study the
[Codex loop](https://openai.com/index/unrolling-the-codex-agent-loop/) and
[App Server](https://openai.com/index/unlocking-the-codex-harness/) as references.
[LLM4](llm_agents.md#llm4) projects typed observations from a mission-local evidence store.
Filter by information date before selecting revisions or compressing references.
[LLM6](llm_agents.md#llm6) binds a primary hypothesis before any scores and checks
the proposed verdict against a replayed fixed family. The holdout stays sealed.
[LLM8](llm_agents.md#llm8) commits a host-admitted release and its bounded
work allowance together before a worker resumes.
[LLM9](llm_agents.md#llm9) records a checked handoff and exposes only
reconstructed validation statistics to a separate reviewer. The same total
budget and deterministic evidence gate apply to self-review.
Keep the QAH loop and recovery logic independent of any external agent runtime.
Use simpler deterministic jobs when all decisions are known in advance.
There is no chat UI or general-purpose coding assistant deliverable.

The [mission design](llm_agents.md) defines how to bound autonomous research,
test interruptions and separate evidence from model memory. [LLM10](llm_agents.md#llm10) proposes one of four
allocation rules in a synthetic mission. Each request is bound to its own
account snapshot. Independent optimization, risk, order and ledger components
control execution. Keep inference outside the per-tick matching loop.
[LLM11](llm_agents.md#llm11) reuses that proposal interface with a separate
paper grant and an account-bound worker. An uncertain model call stops the
mission because inference lacks an authoritative lookup. An uncertain order
has a durable identity and can be queried at the [local broker](#local-paper-execution).
The host can fence the account without the model. Live deployment requires a separate decision.

[LLM18](paper_management.md) binds each replay worker to a fresh v2 authorization.
Renewal preserves its budget. A replacement must wait for a new close.
The host commits the observation before inference and serializes local submission
with task cancellation. The account checks the observed journal tip and records
the proposal digest. Reconcile an interrupted receipt by its original evidence.
Audit the decisions and the settlement journal separately. A balanced account
can still contain management errors.

[LLM12](llm_agents.md#llm12) holds the prompt, budgets, input tapes and
proposal checks fixed across a direct daily loop and QAH. Score each choice
against the volatility visible to its author. Earlier choices affect later
account states, so use separate fixed observations when comparing models.
Reconcile the paper worker against the direct ledger and score recovery only
when the designated interruption actually occurred. An over-limit proposal
can demonstrate a working risk control while failing the model task.

[Cross-mission memory](evidence_memory.md) lets a host publish verified research
evidence from QAH or a pinned Phase 25 report. A reader gets only the latest
visible revision per authorized source, with explicit publication, availability
and receipt constraints. Preserve adverse evidence within the byte budget or
fail the request. Neither the context nor a citation can authorize an action.

[Literature proposals](literature.md) consume two host-checked summaries.
The host reconstructs citations, checks the plan and every bounded decision,
and independently regenerates the archived sample. One unscored Phase 25
declaration records the primary test, alternative mechanism and stopping rule.
Registration and verification share a transaction under a stable evidence
snapshot. The planner receives no registry, evaluation or trading capability.

[Generated research code](research_code.md) receives one chronological
price window at a time. Only the disposable [numeric worker](isolated.md)
parses submitted syntax. The host owns clocks, reference values and the
journal. A separate local grant enables execution. Missing isolation closes
this path, without changing the `lab.v1`, MCP or broker permissions.

[Factor discovery](agent_discovery.md) freezes each planner’s signed return
windows before any scoring. A shared Phase 13 registry separates the original
attempt, replay and fresh sample. An independent rank and maturity calculation
checks the daily evidence. Failed families retain all attempts and withhold
conclusions. The host grades model answers separately from its own tests.

[Research teams](research_teams.md) share one predeclared, replicated panel.
The scheduler owns a persistent task graph and one cost ledger per arm.
Fresh reviewers cannot see the first vote. Both arbitration paths receive
two sets of evidence and must pass the same independent host checks.
An unknown inference result stops the arm without issuing another call.

### Mission duration and market clocks

[Mission timers](../src/qfe_infra/mission_clock.py) keep duration budgets
separate from the market data clock. On Linux, a boot identity digest scopes
a [suspend-aware monotonic clock](https://docs.python.org/3/library/time.html#time.CLOCK_BOOTTIME)
shared by processes. Each check charges the greater of elapsed wall time
since creation and the prior charge plus the boot-clock interval. The check
and its next durable event share one checkpoint. Worker loss cannot reset the
origin or make offline time free. Forward corrections can exhaust a budget early.

After a reboot, require wall time to cover at least the recorded charge before
starting a new interval. Legacy checkpoints and hosts without this clock retain
wall-time accounting. Explicit expiries are checked against UTC and the charged
duration. A clock earlier than creation cannot authorize an absolute deadline
or a wall-clock paper grant. A missing reading after successful initialization
does not discard the durable anchor. A notification rejected for expiry or
budget exhaustion latches that decision for the next worker. For wall-clock
quotes, elapsed duration also supplies a lower bound on age, while receipt
and future-data checks still use UTC. Replay checks publication, receipt and
market-time order independently. This relies on trusted local clocks and
storage. It cannot defend against a coordinated rollback of both.

### Model responsibilities

| Area | Question | Outputs and checks |
| --- | --- | --- |
| Economics | What mechanism links preferences, constraints, news and prices? | Economic states, shocks and counterfactuals with stated identification assumptions |
| Econometrics | What can be estimated, with what uncertainty? | Coefficients, robust errors, diagnostics, forecast comparisons and sensitivity to specification |
| P · physical measure | What future states and returns do we expect given information available now? | Conditional means, covariance, distributions and joint paths with out-of-sample calibration checks |
| Q · risk-neutral measure | What prices are consistent with market quotes and a chosen pricing model? | Calibrated curves, surfaces, values, sensitivities and pricing residuals with no-arbitrage tests |
| Empirical asset pricing | How do exposures, preferences and risk compensation connect P and Q? | Factor premia, stochastic discount factors (SDFs), moment restrictions and held-out pricing errors |
| Individual portfolio choice | Given prices and P dynamics, how should this investor consume and invest? | Value functions, feedback policies, feasibility and welfare after costs |
| General equilibrium asset pricing | Which prices support optimal agent choices and market clearing? | Equilibrium prices, risk premia and pricing kernels, with optimality and clearing residuals |
| Market microstructure | What could a participant observe and execute at that time? | Local quotes, liquidity, queue estimates, fills, latency and execution shortfall |

The model choice is independent of simulation frequency. A future or option can be
studied on daily bars or in an order book using the same contract definition.
A P forecast can condition on Q-implied features observable at decision time.
Never treat a risk-neutral probability as a physical forecast without an explicit model.

### Shared stochastic analysis

[Phase 16A](derivatives.md) provides correlated Brownian increments, exact
geometric Brownian paths and a one-dimensional diffusion generator on
nonuniform nodes. These [NumPy tools](../src/qfe_infra/stochastic.py)
can also support Phase 17. Itô's log correction belongs to the stock process.
The [European solver](../src/qfe_infra/derivatives/difference.py) owns
the forward transformation, payoff, boundaries and time integration. It
calls SciPy's banded linear solver through the optional pricing extra.
This separation lets a wealth-control problem choose its own objective
and time integrator without importing an option model.

Each process declares its measure, state variables, drift, diffusion, units and clock.
When linking P and Q diffusions via Girsanov's theorem, specify the market price
of risk and verify the density process is a martingale. Keep the payoff, objective,
boundary conditions and solver with each application.

- **Phase 16** values contractual cash flows under Q. Use Feynman–Kac to connect
  conditional expectations to pricing PDEs for European claims. The numeraire
  determines the discounting convention.
- **Phase 17** optimizes consumption and holdings under P. The controls enter
  wealth dynamics and the Hamilton–Jacobi–Bellman (HJB) equation. A strategy
  holding derivatives can call Phase 16 for conditional marks along a P path.

The numerical grid, policy evaluation schedule and execution calendar can differ.
Report discretization error separately from sampling uncertainty and trading costs.

### Individual portfolio choice

[17E–17H](control.md#17e) separate stochastic investment opportunities,
proportional trading costs and unspanned income risk. The discrete terminal-wealth
benchmarks isolate frictions from intermediate consumption. [Policy replay](control.md#17h)
uses the existing cash equity engine, with daily financing and reserved withdrawals.

The [Phase 17 investor](roadmap.md#phase-17--stochastic-control-and-dynamic-portfolio-choice)
takes prices and conditional P dynamics as given. Specify initial wealth, horizon,
income, liabilities, trading constraints and the bequest objective separately from
market estimates. The investor chooses a preference model and parameters. The
solver returns consumption rates and portfolio decisions conditional on the state.
Keep the [single-period optimizer](risk.md) as a benchmark. Its variance penalty
`risk_aversion` has no automatic mapping to a lifetime utility parameter.

Time-additive CRRA utility links relative risk aversion γ to the elasticity of
intertemporal substitution ψ through ψ = 1/γ. Specify the subjective discount rate
ρ separately from the market short rate. [Epstein–Zin preferences](https://people.bu.edu/lepstein/files-research/EZ1989.pdf)
allow γ and ψ to vary independently. For continuous time, use a
[Duffie–Epstein stochastic differential utility](https://people.bu.edu/lepstein/files-research/SDU1992.pdf)
aggregator with consumption and continuation utility. Match its normalization and
terminal utility to the additive benchmark when testing the CRRA restriction.

### Stochastic control and reinforcement learning

[Phase 17A–17D](control.md) define the investment problem and its reference solutions.
[Phase 21](roadmap.md#reinforcement-learning-in-phase-21) adds optional
reinforcement learning (RL) solvers. First compare analytical, numerical HJB
and learned policies under known dynamics. Then repeat with estimated dynamics
to separate policy approximation from forecast error. Earlier phases must run
without an RL library or a trained policy.

| Responsibility | Design decision |
| --- | --- |
| Problem | Specify the horizon, decision clock, admissible actions, state dynamics or sample source, objective and terminal conditions. |
| Environment | Expose only observations and feasible actions known locally at decision time. A partially observable Markov decision process (POMDP) allows the policy to use its history or a filtered state while the simulator keeps latent variables private. |
| Solver | Model-based methods can query an explicit transition model. Model-free methods learn from sampled transitions. Both return policies that can be evaluated independently of training. |
| Execution | Route proposed targets or orders through the account and execution rules. Record requested actions, rejections and actual fills separately. Enforce hard limits even when training uses penalties. |
| Evaluation | Reconstruct trading outcomes from the ledger. Report utility, hedge loss or execution shortfall in the original units alongside any training reward. |

The [21D allocator](strategy_books.md) uses the Phase 15 close hook after
fills and marking, before submission. Only net external orders reach the
cash account. Virtual books settle internal crosses at the next open and
share actual commissions by external filled lots. A separate mark-to-market
check excludes transfers from returns and ties every book to the net account.
[Phase 27](strategy_operation.md) computes Euler contributions from actual
holdings, including duplicate picks. Its research-only allocator uses current
closing prices and five prior finalized alarms. A separate evaluator checks
injected events against both fixed and adaptive books on the same tape.
The [learning studies](roadmap.md#reinforcement-learning-in-phase-21) stay
optional, including the [separate proposal journal](learning_factors.md).

For example, a daily allocation policy observes the marked account at the close
and emits [target weights](allocation.md#from-targets-to-trades). The existing
replay sizes orders and checks them again at a later open. A gap can prevent a
fill. The next observation must reflect the holdings actually acquired. Charge
fees and financing once. Distinguish a contractual terminal payoff from a data
cutoff that truncates a trajectory.

For time-additive utility, discount consumption over the actual elapsed time.
For Epstein–Zin preferences, carry continuation utility through the recursive
aggregator and verify the additive limit. Declare how any tail-risk objective
aggregates across decisions. Report the effect of exploration or regularization
separately when comparing a learned policy with an unregularized optimum.

#### What the data can support

- **Historical replay** can vary a price taker's allocation along a fixed price
  path under stated fill assumptions. For execution or market making, use an
  interactive simulator to study how other participants might react to an order.
  Report sensitivity to the assumed impact, queue and latency models.
- **Offline RL** needs logged decisions and outcomes for learning from a prior
  policy. Record the observation, action, elapsed time, outcome, next observation,
  termination reason and behavior policy, including action probabilities where
  required. Check action coverage and identification assumptions before estimating
  another policy's value. Daily bars alone cannot identify counterfactual fills.
- **Simulation** permits exploration on synthetic paths. Keep exploration isolated
  from brokerage adapters. Report synthetic, historical and paper results separately.

#### Adaptive factor discovery

A search policy proposes typed expressions to the Phase 13 evaluator. The
evaluator uses mature labels on inner training folds and returns each proposal's
incremental contribution to the current factor set. Keep labels out of expression
inputs. Reserve validation for model selection and seal the test period until
selection is frozen.

The [Phase 13A registry](experiments.md) declares a fixed family up front.
For adaptive search, add a separate declaration for the grammar, feedback rule,
budget, seeds and stopping rule. Append each proposal before scoring it, then
record its outcome, including duplicates, invalid expressions and failed trials.
Replay the proposal sequence and account for the full search in multiplicity
checks. Preserve the original fixed-family replay contract.

### General equilibrium asset pricing

[CE7](equilibrium.md) specifies representative or heterogeneous agents,
endowments, asset supplies and trading opportunities. Solve for prices and
allocations jointly. Record how agent preferences were identified or calibrated.
Keep these parameters separate from the individual investor's settings even when
both models use Epstein–Zin utility. A fitted [Phase 12 SDF](asset_pricing.md)
alone establishes neither individual optimality nor market clearing.

An equilibrium model may supply dated conditional premia or joint scenarios
under P. For example, a recession scenario with a higher equity premium may
also expose the investor to simultaneous losses in earnings and stocks. The
investor's policy weighs both effects when setting targets. If the conditional
law, objectives and feasible choices are unchanged, so is the optimal policy set.

Evaluate equilibrium conditions and held-out pricing errors separately from
investment performance. Test any incremental information against a simpler
forecast with the same investor, decision dates, data vintages and costs.
Compare out-of-sample consumption equivalents and liability shortfalls after costs.

### Structural macroeconomics and mean field games

The [Phase 14 nowcast](economics.md) estimates a filtered state. Policy
counterfactuals additionally need behavioral equations, a policy rule and a
description of how markets clear. A dynamic stochastic general equilibrium
(DSGE) model makes these assumptions explicit. A heterogeneous-agent New
Keynesian (HANK) model also tracks the distribution of household states and
includes nominal rigidities. Test its transmission mechanism separately from
the forecasting performance of Phase 14.

[CE2](economics.md#ce2) separates a published discrete-grid replication from a
unit-labor calibration. Julia solves household choices and capital supply. Python
checks policies, mass transport, prices and resources on the declared grid.
[CE4](economics.md#ce4) solves quarterly deterministic perturbations in Julia. Python
checks root counts, infinite-horizon linear policies and nonlinear equations.
CE2 annual rates and CE4 quarterly shocks require explicit conversion before reuse.

Share the numerical work where the equations coincide. In a continuous-time
[heterogeneous-agent model](https://academic.oup.com/restud/article/89/1/45/6149490)
without aggregate uncertainty, solve the household HJB backward given prices.
Propagate the distribution forward with the Kolmogorov forward equation (KFE)
under the resulting policy. With a row generator `A` and column vector of
probability masses `m`, the discretized KFE is `dm/dt = Aᵀ m`. At stationarity check
`Aᵀ m = 0`, nonnegative masses and unit total mass. Adjust prices until markets
clear. [CE3](economics.md#ce3) checks this joint solution and independently tests
transient probability transport. [CE5](economics.md#ce5) solves finite-life HANK
with one or two assets. Julia composes sequence-space Jacobians and Python checks
them against household Euler derivatives and nonlinear equilibrium perturbations.

[CE6](economics.md#ce6) separates the structural solution from statistical inference.
Julia compiles the CE4 capital policy and stationary covariance for each persistence
value without seeing observations. Python verifies the policy and runs a forward
Kalman filter over first releases. A two-dimensional quadrature keeps uncertainty
over shock persistence and scale in the predictive distribution. CE5 responses
support a separate synthetic finite moving-average exercise. The GDP comparison
uses the RBC model and a frozen empirical autoregression. Neither the filter
nor the forecast assigns causal interpretations to historical innovations.

A mean field game (MFG) couples each agent's best response to a population
distribution or aggregate action. Verify that the induced population reproduces
the one agents anticipated. In [trade crowding](https://arxiv.org/abs/1610.09904)
the coupling can be aggregate trading speed through price impact. Specify that
interaction separately from the market-clearing equations in HANK. With common
shocks the relevant distribution is conditional on the shared history. The
deterministic forward equation above covers the initial benchmark only.
[CE8](crowding.md) solves a deterministic crowding game in Julia. Python checks
the aggregate path, individual deviation costs and convergence to a continuous solution.

[CE9](investment.md) solves the issuer's annual investment policy with a
nonnegative gross investment constraint and a separate cap on equity financing.
Julia iterates the marginal value of capital backward and simulates investment
forward. Python solves the full finite horizon directly, verifies the cash flows
and checks marginal values by perturbing individual constraints. Owner value
includes distributions net of injections and a single terminal liquidation.
The monthly portfolio archive does not identify these firm-level parameters.

[CE10](asset_demand.md) takes CE9 claim values as anchors in a synthetic
two-fund demand system. Point-in-time holdings go through Phase 14E. A known
exclusion violation vetoes a strong first stage. Weak identification can leave
the elasticity confidence set unbounded. Admit only identified substitute
preferences to the flow scenarios. Julia clears fixed supplies with cash as
an outside good. Python checks each investor's budget, funding, prices and
local derivatives independently. A change in the firm anchor holds supplies
fixed and does not feed prices back into the firm's investment decision.

[CE11](liquidity.md) uses the CE10 two-fund clearing problem to construct a
pair of possible payoffs. Julia propagates the joint distribution of hidden
value and public order histories. Python checks quotes against Phase 14E,
transfers against zero profit and the separate auction against its analytic
solution. [Historical spreads](taq_spreads.md) use SIP times and ex-post
marks. They cannot identify the structural fraction of informed orders.

[CE12](macro_finance.md) adds balanced floating rate settlements to the
two-asset CE5 household budgets. Each design faces the same policy
innovations. Prices, consumption and asset choices adjust together. Python
checks the implied exposures and equilibrium responses. A separate
[SCF calculation](survey_exposure.md) applies the impact prices to fixed
survey balances. It does not feed observations back into the model.

[CE13](structural_inference.md) inverts the CE11 four-order sign distribution
at known reporting error rates. Julia enumerates the latent paths and simulates
auxiliary statistics using common draws. Python generates separate observations,
checks the binding functions, inverts finite-sample tests and integrates the
posterior under two priors. Truth enters the scoring stage after estimation.
A fully randomized report has a flat likelihood, so simulated estimators return
the full grid and withhold point estimates.

[CE14](empirical_validation.md) freezes the two RBC mixtures and the AR
coefficients before the first evaluation origin. Only filtered states and
observable lags update. Both models share the first-release calendar and
one action set. Training identification, forecast losses and the synthetic
utility comparison remain separate. Revised GDP is a retrospective stress.

### Corporate finance and product markets

The [third research cycle](corporate_finance.md) connects an issuer's
financial statements to product markets, corporate decisions and the
valuation of investor claims. Preserve four boundaries as the models evolve.

| Boundary | Responsibility |
| --- | --- |
| Filing to statement | Keep the original fact, units, fiscal period, publication and availability times. Record each derivation and amendment. Extend the [quarterly schema](fundamentals.md) without changing the meaning of existing fields or historical factors. |
| Operations to forecast | Distinguish realized accounts, forecasts conditional on information at the cutoff and counterfactual scenarios. Map products to issuers and fiscal periods explicitly. [Investor demand](asset_demand.md) and product demand have different observations and identifying assumptions. |
| Firm to claim | Specify the investment and financing policy, taxes, payment dates and claimant. Reconcile the value of operations to common equity before converting to a per-share value. A [kernel normalized for excess returns](../src/qfe_infra/asset_pricing/kernels.py) needs a discount level before it can price cash payments. |
| Research to decision | Verify forecasts against later disclosures, check pricing identities independently and evaluate any portfolio rule in a separate replay. A market quote is an observation. A valuation depends on the analyst's assumptions. Neither confers order authority. |

Python owns the dated input selection, estimation and independent checks.
Use the [Julia batch interface](#python-and-julia-process-boundary) for
structural firm and equilibrium solves. Users retain their issuer coverage,
proprietary assumptions, forecasts and investment mandates. External clients
and QAH can use the same research operations under explicit grants.

The [issuer package](../src/qfe_infra/corporate/) extends the existing
quarterly statement schema. A separate pro forma type prevents a projection
from becoming a target in the [forecast replay](issuer_forecast.md).
[Product markets](product_market.md) pass prices and quantities to the
projection through dated operating assumptions. A structural scenario
requires an explicit mapping from products to issuers. A financial
statement alone cannot supply demand elasticities or marginal costs.

[Dynamic finance](dynamic_firm.md) and [production pricing](production_pricing.md)
share a production technology. They solve different financing and market
environments. Keep a borrower's competitive loan price distinct from a
household's valuation of traded equity. Compare [WACC](corporate_valuation.md)
with state prices only under a common payment and risk specification.
The [issuer mission](issuer_mission.md) grants a fixed set of research
choices and reuses QAH checkpoints. An independent journal and perpetuity
calculation determine whether a proposed report may be returned.

### Economic research priorities

- **Microeconomics.** Investigate firm pricing power, investor demand elasticities,
  information asymmetry and adverse selection. Distinguish a measured proxy from
  a structural parameter. Document the identifying variation and competing mechanisms.
- **Macroeconomics.** Preserve the release history and filtered states when
  extending the nowcast. Historical smoothed states may use future observations,
  so keep them out of realtime features. Compare [structural scenarios](roadmap.md#computational-economics-with-julia)
  with reduced-form evidence on matched dates.
- **Econometrics.** Reuse [existing estimators](econometrics.md) for panel,
  time-series and causal studies. Test serial dependence, overlapping labels
  and weak identification. Add estimators robust to noisy high-frequency observations.
- **Discovery.** Register the hypothesis, sample, universe, transform, source versions,
  code revision, seeds and costs. Record the full trial family, including failures.
  Select on training and validation data, account for multiplicity and reserve an
  untouched evaluation period. Report prediction, causal and pricing tests separately.

### Shared state and the P/Q boundary

A market snapshot should identify its cutoff, source versions, observation and
availability times, instruments, currencies, calendars, units and stale data.
For macro data, retain both the reference period and the vintage. A vintage date
alone may be insufficient for intraday decisions. Apply the later of publication
and provider availability, with an explicit fallback for unknown timestamps.

Use distinct fields for observed quotes, executable bid/ask, modeled value, accounting
mark and settlement price. A forecast or scenario should carry its measure, horizon,
units and time basis. Q calibration must also record its numeraire, discounting,
curve conventions, input quotes, fit errors and rejected observations.

**First joint experiment — variance risk premium.** Freeze the decision timestamp.
Forecast realized variance under P using a historical benchmark. Estimate comparable
Q variance from a dated, filtered option chain. Define the spread as Q minus P.
Match underlying, interval, variance definition and annualization. Do not substitute
a single at-the-money implied volatility for an entire option strip. Evaluate the
subsequent realized variance only after the window closes. Report uncertainty,
hedging assumptions, costs and tail exposure separately.

**Second experiment — the term premium.** Estimate a physical short-rate path from
vintage macro and survey observations. Fit the pricing dynamics to dated rates.
Document convexity adjustments, uncertainty and how the two dynamics are identified.

**Portfolio scenario test.** Simulate future market states under P, including changes
to volatility surfaces and curves. At each horizon revalue remaining contracts under Q
using only the scenario state. Add exercise, settlement, hedging, financing and fees
once. Reconcile position-level cash flows to portfolio P&L. Test expiry, a flat
scenario and a hand-priced contract before scaling up.

[Phase 18](joint.md) implements these checks with dated synthetic quotes,
surveys and paths. The revaluation experiment resets conditional Q marks at
each close and trades the prior hedge decision at the next open. Its curve and
volatility scenarios have no fitted dynamic change of measure. The separate
investor experiment maps CE6 shock estimates into CE7 consumption scenarios
by assumption. It freezes a conditional model and an empirical distribution
before evaluating one investor on paired synthetic dates. Prices, forecasts
and net consumption have separate diagnostics.

### Assets and simulation

- **Shared contracts.** The [registry](../src/qfe_infra/instruments.py)
  identifies an equity across ticker changes and distinguishes individual futures
  expiries. Each version specifies venue, calendar, currency, tick, lot and
  multiplier. The optional replay adapter checks effective and known terms
  before the open. Passing the registry separately from strategy configuration
  keeps future revisions out of callbacks and run summaries. Existing symbol-only
  runs retain their supplied timeline.
- **Settlement and lifecycle.** [Futures inputs](backtesting.md#settlement-and-margin-inputs)
  use explicit trading intervals and a separate clearing calendar. An overnight
  open can precede the UTC session label, so a daily contract lookup could
  include later information. Preserve all dated versions for pre-open selection.
  Resolve the final mark against the last tradable terms, even after expiry.
  The fixed-position variation check freezes each price at its own cutoff.
  The [futures account](backtesting.md#futures-account) banks corrections
  when observed and reconciles each dated fill against the latest endpoint.
  Continuous futures series remain research inputs.
  The [European account](derivatives.md#european-lifecycle) composes a stock
  hedge with one fixed deliverable. Exercise and assignment create obligations.
  Settlement posts cash or shares against strike cash. Adjusted deliverables
  and early exercise require separate contract rules.
- **Daily replay.** Retain the existing cash book and full-fill callbacks for
  strategy compatibility. The opt-in [accounts](../src/qfe_infra/accounts)
  consume the same close-time `OrderEvent`. Their decimal execution records
  retain each fill sequence and fee. The equity margin ledger owns stock
  loans, forced exits, working orders and [group exposure](backtesting.md#paired-and-linked-orders).
  These finite input replays accept explicit opening capacity. The [synthetic venue](venue.md)
  derives capacity from resting orders in a separate simulation. The two account types have separate
  funding and reconciliation rules. They do not cross-margin positions.
- **Separate microstructure simulator.** [Historical replay](book_replay.md) covers
  trades and best quotes, price-level depth (MBP) and order-level messages (MBO). Record exchange time,
  receive time, sequence, order arrival, execution and response. Keep exchange state
  separate from the strategy's local view. Specify deterministic ordering for ties,
  gap recovery and venue-specific allocation. Historical replay cannot reproduce
  counterfactual market impact. For agent-based computational economics (ACE),
  compare fixed and adaptive economic agents in a separate interactive market.
  Use the same exogenous shocks to study price formation, liquidity and crowding.
  [Phase 20C](interactive.md) pairs fresh FIFO simulations under identical
  external orders. A separate continuous-quantity experiment compares a finite
  population with CE8. Test unilateral deviations separately from learning performance.
- **Order flow.** Share features across frequencies. Declare required depth, direction
  inference, confidence, sampling clock and availability. Compare reconstructed books
  against known snapshots before using imbalance or realized-volatility features.

### Engineering constraints

Follow the [language boundaries](#languages-and-dependencies). For native code,
evaluate CMake, Python bindings and batch array interfaces with a small benchmark
first. Keep ownership and lifetimes explicit.
The [first native kernel](ticks.md) scans little-endian message headers through
a synchronous C interface over owned NumPy arrays or read-only mappings.
The Python streaming tracker remains the reference for per-message replay.
The [bar replay kernel](native_replay.md) has its own versioned C interface.
It consumes signed share schedules for independent cash accounts. The default
Python path uses the strategy and account callbacks. Native runs bind the
library digest separately from the Python implementation and never change
the backend of an archived experiment.
Test native code with sanitizers, differential replay and repeatable benchmarks.
Report hardware, build flags, throughput, memory and tail latency. Avoid a Python
callback for every tick on the native fast path. Rust is deferred.

Keep PostgreSQL for structured state and provenance, and Parquet for research tables.
Evaluate Arrow or memory-mapped replay formats against measured workloads. New commands
should support unattended use, clear exit codes and machine-readable output.

### Local paper execution

[Phase 22](paper.md) isolates the daily operator from a dedicated, simulated
broker. A single client writer and a separate SQLite broker journal avoid
assuming a distributed transaction. Before retrying, query the same client
order key and match the account, market history, notices and balances. The
client revalues the actual fills and checks the broker's limits independently.
Submission is possible only for a fresh closing observation. A stop request
also works while the client is busy. Confirm cancellation or prior fills
before reporting a stopped account. The process transport has a fixed local
executable and no network routing. Keep paper execution isolated from live accounts.

## Cycle six review

The [implementation map](engineering_review.md) traces state ownership, optional
dependencies, static cycles and independent checks through the fifth cycle.
The [acceptance criteria](cycle_six.md) preserve research-grade complexity while
removing accidental coupling. Keep solver entry points independent of discovery.

The [public index](capabilities.md) describes selected methods at the installed
revision. It reuses the model catalog and exposes conditional
[relationships](relationships.md) at inspection time. A relationship records
what has to hold for a specific comparison or transfer. Traversing several
edges cannot establish compatibility. The user project supplies its mapping,
checks each quantity and can reject every candidate. A solver keeps its own
state space and numerical contract. No registry process participates in a solve.

At the research boundary, [design review](research_design.md) records the
estimand and what could invalidate it. [Research facts](claims.md) bind a
calculation to dated inputs. [Independent checks](verification.md) test
particular outputs. The project must still justify the identification argument.
The [mission host](recovery.md) controls durable effects and grants.
At the investment boundary, [order audits](decision_audit.md) separate intent
from matches and [statements](settlement.md) separate rights from spendable cash.
These checks can be adopted individually in existing studies.
