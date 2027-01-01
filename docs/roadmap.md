# QFE Infra · Roadmap

[Next milestone](#next-milestone) · [Native simulation](#native-simulation-and-trading-core) · [Project consolidation](#project-consolidation) · [Execution sequence](#execution-sequence) · [Architecture](architecture.md) · [Validation](validation.md)

[QFE Infra](../README.md) connects computational economics, asset pricing,
empirical research and simulated execution for researchers and LLM agents.
The fourth research cycle connects [structural models](reference_models.md),
[issuer research](corporate_finance.md) and [simulated investment](integrated_investment.md).
See the [flagship results](research_evidence.md#monetary-policy-and-market-execution)
and [independent analyst evaluation](integrated_agents.md). Earlier milestones include
Phase 15, [Phase 16](derivatives.md), [Phase 17](control.md), [Phase 18](joint.md),
[Phase 19](ticks.md), [Phase 20](#phase-20--market-microstructure),
[Phase 21](#phase-21-research-sequence), [Phase 22](paper.md),
[Phase 23](account_integrity.md), [Phase 24](empirical_pricing.md), [Phase 25](reliability.md), [Phase 26](capacity.md),
[Phase 27](strategy_operation.md), [Phase 28](paper_supervision.md),
[CE1–CE7](economics.md#ce1), [CE8](crowding.md), [CE9](investment.md),
[CE10](asset_demand.md), [CE11](liquidity.md), [CE12](macro_finance.md), [CE13](structural_inference.md),
[CE14](empirical_validation.md),
LLM1 and [LLM3–LLM18](llm_agents.md#llm3).
LLM2 adapters are implemented with [partial client coverage](llm_agents.md#外部客户端).

| Track in this checkout | Owns |
| --- | --- |
| [Phase 1–58](#research-and-engineering-sequence) | Research data, issuer analysis, financial models, accounts, execution and market simulation |
| [CE1–CE28](#computational-economics-with-julia) | Computational economics, industrial organization, structural estimation, equilibrium pricing and mean field games |
| [LLM1–LLM29](#llm-agent-engineering) | External tool access, an independent mission runtime, evaluation and autonomous research and paper trading |

Check the [implementation record](#implementation-record), Git and tests before
starting. Use the number and name together. The [architecture](architecture.md#agents-and-llm-agents)
distinguishes economic agents from the LLM agents that use QFE Infra.

## Next milestone

**No new research cycle or release is scheduled.** The [sixth cycle](cycle_six.md)
shipped in [0.4.0](validation.md#public-release-040) at `bb452cd`.
[LLM2 client coverage](#llm2--outstanding-native-client-verification)
remains partial and A2 remains deferred. For ongoing work, use the scope
and acceptance checks of the [contribution](../CONTRIBUTING.md#plan-a-larger-contribution)
you are working on.

## Agent-oriented economic research architecture

The [sixth cycle](cycle_six.md) connects method discovery, economic
assumptions, independent controls, research evidence and recoverable
calculations. See the [architecture review](cycle_six_review.md), the
[ten readings](teaching.md) and the [external comparison](agent_research_review.md).
The examples preserve professional models and their limitations. Evidence
of improved software behavior and evidence of improved research outcomes
require separate checks.

## Research-grade models, empirical foundations and professional applications

The fifth cycle built on the [model audit](model_audit.md) and
[library comparisons](library_review.md). Keep small verified controls.
Use the US for selected dated L2 references. An L3 study supplies its own
population, estimates, decision rule and account. Report mismatches and
unidentified quantities even when numerical checks pass.

| Scope | Acceptance evidence | Status |
| --- | --- | --- |
| 43 · Model lifecycle | Recompute a changed equilibrium and a different GDP calendar. Verify resources, posterior covariance, vintage and restoration. | [Implemented](reference_models.md#changing-the-research-design) |
| 44 · Econometrics | Nonlinear and simulated estimation, identification, dependent inference and stability | [Verified on synthetic samples](professional_inference.md) |
| 45 · Calibration inputs | Combine survey implicates and sampling error. Track revisions and terminal payouts. | [Implemented](calibration_inputs.md) |
| CE22–25 · Households, structural estimation and US references | Check distributions, policy responses, shock recovery, fit dates, uncertainty and untargeted moments. | [CE22](heterogeneous.md), [CE23](structural_nk.md), [CE24](heterogeneous_policy.md) and [CE25](us_editions.md) implemented |
| 46–47 and CE26 · Asset pricing, issuers and competition | Compare risk prices, forecasts, financing and consumer substitution against independent controls. | [46](professional_pricing_factors.md), [47](professional_issuers.md) and [CE26](professional_io.md) implemented |
| 48–50 · Claims, portfolios and execution | Address rare payoffs and unused sectors. Compare dated prices, constrained policies and execution with observable inputs. | [48](professional_pricing.md), [49](professional_portfolios.md) and [50](professional_execution.md) implemented |
| LLM23–25 · Model choice and review | Make model evidence discoverable, constrain calibration and score analyst errors separately from host enforcement. | [Tested on bounded tasks](model_missions.md) |
| 51 · Replication and transfer | Reproduce representative results and use installed interfaces from an independent project. | [Verified locally](replication.md) |

**Limits of this cycle.** The [survey](calibration_inputs.md) supplies
a cross section. Income persistence and nominal rigidities require
additional assumptions. The [HANK experiment](heterogeneous_policy.md)
checks policy sensitivities and leaves high-dimensional posterior
estimation open. The [US references](us_editions.md) have local
builders, with no distribution of estimates or data. Industry pricing
uses one retrospective vintage. Execution costs remain conditional on
[unobserved parent orders](professional_execution.md). Neither local
GGUF produced a verified fit in the [bounded tasks](model_missions.md).
These results set limits on use. They do not authorize further research
missions, portfolio actions or a release.

## Integrated Economic Research & Investment Decision Systems

The fourth cycle tests whether a researcher can change data providers,
operating models and investment policies while preserving the information
available to each decision and independently reconciling the resulting trades.
[Project boundaries](architecture.md#reference-models-and-research-projects)
apply to the official example as well as private projects. The three
flagship stages share one [standalone project](../examples/monetary_policy_to_execution/README.md).
V1 uses a stock portfolio, V2 adds protection and alternative execution
schedules, and V3 evaluates transfer and independent analyst review.
These stages describe configurations of the same study.

| Milestone | Deliverable | Acceptance |
| --- | --- | --- |
| [34A–C](integration.md) | Economic quantities, dated research inputs and isolated providers | Reject incompatible quantities. Delay a revision and a parameter update past the close. Reproduce earlier inputs without the generator. |
| [35A–C](reference_models.md) | Local model catalog, lifecycle and portable snapshots | Restore a solution, reject stale inputs and reproduce a filtered forecast without fitting again. |
| [CE18](reference_models.md) | Household and macro reference models | Check HANK and Aiyagari benchmarks and a dated RBC posterior. Identify which moments are measured. |
| [36A–C](integration.md#operating-forecasts) | Operations, financing and forecast revisions | Reconcile quantities, debt, taxes, working capital and cash across statements. Score each forecast vintage on the first release. |
| [CE19](transmission.md) | Household demand | Check heterogeneous substitution, credit eligibility and aggregation against a simpler limit. |
| [37A–C](integration.md#market-expectations-and-physical-forecasts) | Implied expectations and return distributions | Reprice conditional solutions. Compare forecasts on common mature labels and separate valuation from returns. |
| [38](integrated_investment.md) | Investment intent and account state | Distinguish abstention from liquidation. Reconcile partial fills and the next decision. |
| [Flagship V1](../examples/monetary_policy_to_execution/README.md) | From Monetary Policy to Market Execution | Run an external stock and cash study from public records alone. |
| [LLM20](integrated_agents.md) | Research operations | Share dated, constrained domain tools across clients and the local harness. |
| [CE20](transmission.md) | Dynamic operating and investment decisions | Verify policies with an independent small economy and isolate financing effects. |
| [CE21](transmission.md) | Macro transmission and claims | Reconcile channel contributions to prices under explicit cash flow and discount assumptions. |
| [39](integrated_investment.md) | Portfolio protection | Fund shares and index puts jointly. Check premiums, basis risk and final settlement. |
| [40](integrated_investment.md) | Dynamic decisions | Compare feasible policies with an exact finite benchmark after costs. |
| [41 and Flagship V2](../examples/monetary_policy_to_execution/README.md#operations-and-risk) | Liquidity and execution feedback | Hold parent orders fixed before allowing feedback. Rebuild positions under partial execution. |
| [LLM21–22](integrated_agents.md) | Integrated missions and evaluation | Challenge investment proposals, deny unauthorized actions and compare matched tasks including recovery and costs. |
| [42 and Flagship V3](research_evidence.md#monetary-policy-and-market-execution) | Independent validation and transfer | Compare economic and decision alternatives, change industry, replay outside the checkout and publish the evidence and limits. |

## Corporate Finance, Fundamental Analysis & Industrial Organization

The third research cycle follows [0.2.0](validation.md#public-release-020).
It asks how product market competition and corporate decisions affect cash
flows, the prices of financial claims and investor outcomes. All nine
milestones have executable checks.
The [research guide](corporate_finance.md) separates historical disclosures,
synthetic models and local agent evaluations. See the [validation record](validation.md#issuer-research)
for tested environments and remaining limits.

| Milestone | Scope | Acceptance |
| --- | --- | --- |
| [Phase 29](issuer_accounts.md) · Financial accounting | 29A three-statement reconciliation, then 29B archived SEC filings | Apply the same checks to dated issuer records. Trace each amount to its source, reconcile quarters to annual flows and report missing or conflicting facts. |
| [Phase 30](issuer_accounts.md) · Financial statement analysis | Earnings quality, DuPont decomposition, working capital and return on invested capital | Rebuild ratios from the statements. Explain differences in operating and financing classifications and test missing or invalid denominators. |
| [Phase 31](issuer_forecast.md) · Financial forecasting | Direct cash flow forecasts and linked projections of the three statements | Compare seasonal, financial ratio, econometric and ML forecasts on the same first releases. Check accounting identities and report uncertainty and missing targets. |
| [Phase 32](corporate_valuation.md) · Corporate valuation | Cost of capital, discounted cash flow, dividends, adjusted present value and comparable companies | Reconcile firm and equity approaches under matched financing assumptions. Recover a known value, vary growth and reinvestment together and test dilution. |
| [Phase 33](corporate_valuation.md) · Corporate financial policy | Capital budgeting, leverage, tax shields, dividends and repurchases | Recover financing irrelevance in a frictionless fixed-investment case. Introduce one friction at a time and reconcile transfers to each claimant. |
| [CE15](product_market.md) · Industrial organization | Product demand, supply, markups, price responses and entry | Recover known elasticities, check pricing conditions and trace a cost shock into issuer profit. Verify entry against a known cost threshold. |
| [CE16](dynamic_firm.md) · Dynamic corporate finance | Investment, liquidity, borrowing and default under uncertainty | Recover [CE9](investment.md) under its financing and timing assumptions. Check feasibility, policy values, default payoffs and convergence against an independent solve. |
| [CE17](production_pricing.md) · Production-based asset pricing | Household pricing kernels, firm choices and equilibrium claims | Verify optimality, resource constraints, clearing and held-out claim prices. Reconcile with Phase 32 under shared assumptions. |
| [LLM19](issuer_mission.md) · Fundamental research | A dated, reproducible issuer study with independent review | Compare a scripted baseline and an agent at matched information and budgets. Audit sources, forecasts, valuation and counterevidence. Test denial and interrupted recovery. |

## Native simulation and trading core

N1–N7 replaced early bar replay internals against the project's contracts
and independent ledgers. The Python API, CLI, extension points and default
installation remain compiler-free. [Measured gains](native_replay.md#results-and-adoption)
support the optional C++20 backend for fixed close instructions. Adaptive
strategies and allocation still use Python callbacks.

| Step | Goal | Acceptance | Status |
| --- | --- | --- | --- |
| N1 | Identify expensive operations and freeze the replay contract | Profile initialization, replay and reporting on synthetic and local historical bars. Pin timing, callback order, ledger and replacement boundaries with executable checks against S6. | [Complete](native_replay.md#n1) |
| N2 | Establish the C++20 and Python boundary | Build an optional versioned C ABI with explicit sizes and ownership. Exercise contiguous arrays, invalid inputs, ABI mismatch and absence of a compiler or library on the default path. Record a prototype benchmark. | [Complete](native_replay.md#n2) |
| N3 | Replace bar publication and event scheduling | Use indexed columns and deterministic session phases. Verify warmup, UTC alignment, missing observations, corporate actions, prefix isolation, notifications and final cancellation. Compare optimized Python with N1. | [Complete](native_replay.md#n3) |
| N4 | Implement order handling and the cash ledger | Check close reservations, next-open gaps, sequential risk at common marks, lots, fees, splits, dividends and terminal reasons. Compare C++ orders, fills, holdings, cash and NAV with Python and independent arithmetic. | [Complete](native_replay.md#n4) |
| N5 | Support Python strategies and batched accounts | Run existing injected strategies unchanged. Expose an explicit backend for independent accounts sharing aligned bars. Verify batch versus separate runs, isolation, reproducible backend identity and rejection of unsupported semantics. | [Complete](native_replay.md#n5) |
| N6 | Evaluate reuse in high-frequency simulation | Test ordering and missing-data boundaries against tick and book fixtures. Document what can be shared and what requires exchange clocks, depth, latency and separate allocation rules. | [Complete](native_replay.md#n6) |
| N7 | Decide adoption and review the replacement | Run randomized differential checks, historical replay, sanitizer checks, the full regression suite and local package checks. Report workload, toolchain, memory, throughput and latency including conversion. Retain native acceleration only for measured gains. Record the comparison with the original material and the remaining distribution scope. | [Complete](native_replay.md#n7) |

The [source review](publishing.md#scope-and-provenance) records the origins
of the replay interfaces and the scope of the replacement.

## Project consolidation

| Step | Scope | Status |
| --- | --- | --- |
| S1 | Audit the code, local evidence, documentation and known limitations at `c8e74b4` | Reviewed |
| S2 | Adopt QFE Infra and define [self-hosting, model ownership and independent checks](architecture.md#infrastructure-and-user-projects) | Complete |
| S2.5 | [Migrate the distribution and entry points](publishing.md#project-identity) to `qfe-infra`, `qfe_infra` and `qfe` while preserving historical imports and replay | Complete |
| S3 | Document [installation](getting_started.md), [resources](configuration.md), [extensions](extensions.md) and [workflow commands](workflows.md) | Complete |
| S4 | Index [models and calibrations](models.md), [research results, reproduction steps and limits](research_evidence.md) | Complete |
| S5 | Fix [position limits across fills](backtesting.md#opening-position-limits). Check [mission permissions and recovery](llm_agents.md#llm5), configuration, public interfaces, external projects and [earlier results](publishing.md#replaying-earlier-results). | [Complete](validation.md#s5-engineering-reliability-and-compatibility) |
| S6 | Check source provenance, licensing, clean installs, regression results and release artifacts | [Initial audit complete](validation.md#s6-source-and-distribution-checks) |
| S7 | Consolidate public names, Python imports, agent profiles and native symbols. Verify existing clients, archives, a relocated checkout and clean installations. | [Verified locally](validation.md#s7-project-identity-and-compatibility) after 0.2.0 |
| S8 | [Model and methodology audit](model_audit.md). Review the model index, supporting workflows, transfer limits and evidence needed for stronger claims. | [Reviewed](validation.md#s8-model-and-methodology-audit) at `be4ec63` |
| S9 | [Scientific library and implementation review](library_review.md). Identify existing uses, independently compare selected methods and document adoption criteria. | [Four comparisons](validation.md#s9-scientific-library-and-implementation-review) on synthetic inputs. No runtime dependency changes. |
| S10 | [Architecture and teaching review](engineering_review.md). Trace implementation ownership and audit reuse. | [Revisited](cycle_six_review.md) dependency groups, runtime costs, archive compatibility and ten advanced readings. |
| Open-source preparation | Adopt Apache-2.0, DCO sign-off and software citation. Verify the [candidate](publishing.md#testpypi-rehearsal) and provide a [first evaluation](getting_started.md#evaluate-a-candidate). | [Verified locally](validation.md#open-source-candidate) at `0.2.0rc1`. |
| Installation and release checks | Separate [installation, research and contribution paths](../README.md). Check version consistency, produce notes and checksums, and verify clean wheel installs on Python 3.11–3.13. | [Verified locally](validation.md#distribution-workflow). Push and pull request [verification](publishing.md#automated-verification) runs without publication. |
| [TestPyPI rehearsal](publishing.md#testpypi-rehearsal) | Publish a reviewed candidate using GitHub OIDC, match both remote SHA-256 digests, and verify the installed API and CLI. | [Verified on TestPyPI](validation.md#testpypi-candidate) for `0.2.0rc1` at `daaabf6`. Production release remains separate. |
| 5.2 · [Production workflow](publishing.md#production-releases) | Restrict upload to a reviewed final version on protected main. Check the original GitHub Release files, isolate OIDC and allow independent readback. | [Local verification](validation.md#production-workflow) and GitHub environment checks passed before the first release. |
| 5.3 · [Trusted publisher](publishing.md#configure-trusted-publishing-53) | Register the production workflow and environment with PyPI. | Registered by the maintainer and exercised by the first upload. |
| 5.4 · [Final version](../CHANGELOG.md#020) | Align package, replay and citation versions. Provide release notes and installation instructions. | Source version `0.2.0` prepared. |
| 5.5 · [Release validation](validation.md#version-020) | Run the full regression, compare the source and wheel installations, and check the standalone studies. | Passed locally. |
| 5.6 · [Public release](validation.md#public-release-020) | Publish the reviewed files on GitHub and PyPI and verify both downloads and the installed wheel. | [v0.2.0](https://github.com/Weittgenstein/qfe-infra/releases/tag/v0.2.0) published and verified. |

## Community and external use

See the [fork workflow](../CONTRIBUTING.md#work-from-a-fork) and
[AI-assisted contribution guide](../CONTRIBUTING.md#ai-assisted-contributions).
The milestones below record the initial community work after the TestPyPI
rehearsal. See [the checks and their scope](validation.md#community-and-external-use).

| Step | Acceptance | Status |
| --- | --- | --- |
| G1 | Identify final decision authority and credit independent scientific review. Define proposal, conduct and dispute procedures. | [Governance](../GOVERNANCE.md) and [contribution guide](../CONTRIBUTING.md) complete |
| G2 | Use PRs for all changes to main, enforce author sign-off and CI, block deletion and force pushes, and resolve review threads. | [Rules](../.github/main-rules.json) active and verified through GitHub. Templates included. |
| G3 | Run offline domain tests on PRs and reject skipped tests. Keep release checks and full regression distinct. | [Core workflow](../.github/workflows/core.yml) passed locally, on [PR #1](validation.md#community-and-external-use) and on the merged main commit. |
| P1 | Provide separate paths for CLI evaluation, independent projects, reproductions and contributions. Cover economic policy, financial engineering, inference, execution and agents. | [README](../README.md) updated |
| P2 | Show how household behavior, pricing, forecasting and decisions connect, alongside independent policy and market questions. | [Research workflow](../README.md#research-workflow) and [six accounts](../README.md#six-account-study) retained |
| P3 | Install a checked wheel outside the checkout. Reproduce a structural study and test an external strategy with independent arithmetic. | Verified locally. Distribution CI repeats the [standalone example](getting_started.md#build-a-separate-research-project). |
| A1 | Document and exercise external tool discovery and a local QAH mission. Distinguish protocol, native client and inference coverage. | [Usage and limits](llm_agents.md#使用方式与职责) verified within the documented scope |
| A2 | Complete the outstanding native checks. Add remote model adapters with data permissions, measured usage and cost limits, and verify failure and recovery behavior. | Deferred to a later version. QAH has no built-in remote model adapter. |
| E1 | Provide a copyable project connecting monetary shocks to household responses, prices, a learned forecast, constrained decisions and simulated trades. Check timing and exported accounts independently. | [Example](../examples/policy_to_portfolio/README.md) and [sensitivity checks](research_evidence.md#policy-news-and-trading-costs) complete |

### LLM2 — Outstanding native client verification

[Antigravity CLI 1.6.1](validation.md#antigravity-cli) discovered the workspace
skill, listed the tools supplied through ACP and completed one read-only
`lab_show` query. Automatic loading of the workspace MCP configuration,
declaration, trial execution, recovery, replay and denial of unauthorized
access remain unverified in this client. Native Claude Code checks also
remain open. These [client checks](llm_agents.md#外部客户端) are deferred with
A2. Live deployment requires a separate decision.

## Execution sequence

Rows 1–15 record the first two cycles, including the deferred LLM2 checks.
Rows 16–19 cover the [third cycle](#corporate-finance-fundamental-analysis--industrial-organization).
Rows 20–29 cover the fourth cycle and rows 30–34 the fifth. Rows 35–48 cover the sixth. Read each row from left to right.
Only the prerequisites in the track descriptions are technical dependencies.
This sequence records the order of work across tracks. During an active
cycle the maintainer updates **Next milestone** with the first outstanding
acceptance item after each verified increment. Contributors track their
own work in issues and pull requests.

| Order | Milestones | Reason for the order |
| --- | --- | --- |
| 1 | 15B → LLM1 → LLM2 → 15C–15F | Finish settlement inputs, expose an existing offline experiment early, then extend accounting. |
| 2 | 16A → CE1 → LLM3 → 16B–16D | Start Julia alongside stochastic numerics. Prove the independent agent loop with a synthetic task. |
| 3 | CE2 → CE4 → LLM4 → LLM5 | Start discrete households and representative-agent macro before adding continuous time. Make long missions resumable. |
| 4 | 17A–17D → CE3 → CE5 → LLM6 → LLM7 | Share HJB methods, study heterogeneous households, then benchmark autonomous research. |
| 5 | 17E–17H → CE6 → CE7 → 18A–18C | Evaluate individual policies and structural estimates before comparing equilibrium scenarios with empirical forecasts. |
| 6 | LLM8 → 19 → CE8 → 20A–20C | Test event handling, benchmark native code and build the game benchmark before interactive markets. |
| 7 | LLM9 → 21A–21D → LLM10 → 22 → LLM11 | Evaluate LLM collaboration separately from market agents. Validate portfolio proposals and paper infrastructure before autonomous paper orders. |
| 8 | 23A–23E | Match historical prices, security events, permissions and all three account views before enlarging the sample. |
| 9 | LLM12 and outstanding LLM2 client checks | Measure the model separately from the harness. Test Claude Code and Antigravity in isolated workspaces when installed. |
| 10 | 24 → CE9 → CE10 | Build empirical baselines for firm and demand models. |
| 11 | 25 → LLM13 → LLM14 | Define search controls before allowing literature-driven proposals. |
| 12 | CE11 → 26 → CE12 | Connect adverse selection to execution and aggregate financial conditions. |
| 13 | LLM15 → LLM16 → CE13 | Isolate generated research code and measure discovery failures before expanding estimation. |
| 14 | 27 → CE14 → LLM17 | Compare estimated structural predictions and coordinated research with fixed policies. |
| 15 | 28 → LLM18 | Exercise operations before running longer autonomous paper mandates. |
| 16 | 29A → 29B → 30 | Reconcile statements before interpreting ratios or estimating operating drivers. |
| 17 | 31 → 32 → 33 | Score cash flow forecasts before valuation. Establish a financing baseline before varying corporate policy. |
| 18 | CE15 → CE16 → CE17 | Model competition, then firm choices and equilibrium prices. Compare the structural predictions with the frozen Phase 31 forecasts. |
| 19 | LLM19 | Give the agent the same dated inputs, tools and independent checks as a human analyst. |
| 20 | 34A → 34B → 34C | Define the investor information set and test provider substitution. |
| 21 | 35A–35C → CE18 | Check model reuse on calibrated and estimated examples. |
| 22 | 36A–36C → CE19 | Connect operating inputs and household choices to accounts. |
| 23 | 37A–37C → 38 | Test market expectations, predictions and investment decisions separately. |
| 24 | Flagship V1 → LLM20 | Run a complete stock study before exposing it to an agent. |
| 25 | CE20 → CE21 | Add dynamic operations and explain the value of claims. |
| 26 | 39 → 40 | Check shared funding before dynamic hedging. |
| 27 | 41 → Flagship V2 | Measure execution effects and feed fills back to the investor. |
| 28 | LLM21 → LLM22 | Separate research from authorized paper decisions. |
| 29 | 42 → Flagship V3 | Verify transfer, agent tasks and cross-model evidence. |
| 30 | S8 → S9 → 43 → 44 → 45 | Identify failure modes and establish portable estimation and data contracts. |
| 31 | CE22 → CE23 → CE25A → CE24 → CE25B | Validate household and macro models before interpreting distributional responses. |
| 32 | LLM23 → 46 → 47 → CE26 | Connect model evidence with financial applications. |
| 33 | LLM24 → 48 → 49 → 50 | Check calibration and trace the effects of uncertainty through trading. |
| 34 | LLM25 → 51 | Review claims and replicate results outside the checkout. |
| 35 | S10 | Audit the architecture, baseline and teaching paths. |
| 36 | 52 | Bind reported facts to dated evidence. |
| 37 | 53 | Audit sizing inputs and execution assumptions. |
| 38 | 54 | Describe and compare installed methods. |
| 39 | LLM26 | Expose bounded discovery across clients. |
| 40 | 55 | Check the economic meaning of model substitutions. |
| 41 | CE27 | Target and verify nonlinear policy responses. |
| 42 | 56 | Check results with independent methods. |
| 43 | LLM27 | Review a minimal design and escalation criteria. |
| 44 | CE28 | Trace calibration changes and order dependence. |
| 45 | LLM28 | Recover interrupted studies without repeating effects. |
| 46 | 57 | Test a portable accounting boundary before extending it. |
| 47 | 58 | Transfer installed studies and review ten teaching paths. |
| 48 | LLM29 | Check offline behavior and run the authorized, preplanned client comparisons. |

Ranges include all intermediate steps. For Phase 19, document the benchmark
decision even if no native kernel is justified. For external integrations, record
unavailable clients explicitly and keep independent local work runnable.

## Phase 15 — Instruments, accounts and execution (implemented)

| Step | Implemented | Verification |
| --- | --- | --- |
| 15A | [Stable IDs and dated terms](backtesting.md#dated-instruments) for equities and individual futures, optional equity replay validation | Test publication and receipt delays, ticker changes and expiry. Compare orders, fills, positions, fees, cash and NAV exactly, then reconcile independently. |
| 15B | [Overnight trading and clearing calendars](backtesting.md#futures-sessions), separate last trade, expiry and final marks, dated USD settlement prices and margin requirements | Check holiday boundaries, shortened sessions, daylight saving, pre-open terms, roll selection, missing marks, delayed revisions and long and short variation margin. |
| 15C | [USD futures account](backtesting.md#futures-account) with dated fills, corrections and collateral | Reconcile a two-expiry roll against integer cents, including fees, cash, margin and NAV. |
| 15D | [Equity margin account](backtesting.md#equity-margin-account) with cash and stock loans | Reconstruct weekend accrual, deficits, loan recalls and forced exits through missing opens. |
| 15E | [Revisions and partial fills](backtesting.md#order-changes-and-partial-fills) with cancellation | Verify cumulative shares, fees and reservations through fragmented fills, rejected changes and gaps. |
| 15F | [Paired and linked orders](backtesting.md#paired-and-linked-orders) with failure propagation | Audit residual exposure without rolling back fills and compare daily stock ledgers. |

## Phase 14 — Macro and microeconomics (implemented)

See the [economics guide](economics.md) for the offline study, dated inputs,
estimator assumptions and limits on causal interpretation. The [structural models](#computational-economics-with-julia) build on this work.
[CE8](crowding.md) studies a deterministic trade crowding game.

| Step | Implemented | Verification |
| --- | --- | --- |
| 14A | Monthly dynamic factor, filtered regimes and a quarterly bridge | Gaussian conditioning, missing months, release batches and prefix invariance |
| 14B | [GDP study](../examples/nowcast.py) and training records | Forecast and expanding mean on matched first vintages, quarterly block intervals and independent refits |
| 14C | State-dependent policy surprise projections | Prior-close states, pre-release consensus and synthetic response slopes |
| 14D | Gross margin proxies for firm pricing power | Reconcile quarterly flows with annual SEC totals, delay amendments and mask stale filings |
| 14E | Investor demand and adverse selection | Compare IV with a within estimator, check conditional zero profit in a binary information model |

## Phase 13 — Experiments and factor discovery (implemented)

See the [experiment guide](experiments.md) for commands, statistical assumptions
and the separate holdout step. [Adaptive proposals](learning_factors.md) use a separate Phase 21B declaration.

| Step | Implemented | Verification |
| --- | --- | --- |
| 13A | Offline experiment registry | Predeclared families, interruption recovery and archived replay of successes and failures |
| 13B | Typed factor expressions | Reject future references, infer lookbacks and match built-ins on historical prefixes and gaps |
| 13C | Bounded price and volume search | Seeded proposals, complexity limits and complete declarations before scoring |
| 13D | Training-only screening | Partial rank IC against independent regressions, overlap and redundancy decisions |
| 13E | Multiple testing | Joint block sign tests and Holm correction on the full family, calibrated on correlated noise |
| 13F | Rolling feature selection | Paired validation losses, label maturity and future perturbation tests |
| 13G | [Discovery study](../examples/discover_factors.py) | Verify a frozen selection, refit on mature labels and reconcile both holdout ledgers |

## Phase 12 — Empirical asset pricing (implemented)

See [empirical asset pricing](asset_pricing.md) for assumptions and reproducible commands.

| Step | Implemented | Verification |
| --- | --- | --- |
| 12A | Trailing exposures and Fama–MacBeth cross-sections | Known risk prices distinct from factor means, independent regressions and dated HAC |
| 12B | Frozen unconditional and state-dependent premia | Lagged states, future perturbations, separate asset and date holdouts |
| 12C | Traded factor spanning and two-step linear GMM | Joint HAC intercept covariance, direct kernel weights, sandwich and Hansen J |
| 12D | Centered linear SDF and offline study CLI | Known kernel, estimated-mean adjustment, frozen Euler errors and a local snapshot |

## Phase 11 — Econometrics (implemented)

See [econometrics](econometrics.md) for assumptions, samples and reproducible commands.

| Step | Implemented | Verification |
| --- | --- | --- |
| 11A | OLS, diagnostics, HC0–HC3, Bartlett HAC, one/two-way clusters, Wald | Known coefficients, independent sandwich matrices, rank and leverage guards |
| 11B | Pooled, fixed and random effects, Driscoll–Kraay, training adapter | Unbalanced dummy-variable reference, session-level scores, mature labels |
| 11C | AR/VAR, stationarity, cointegration, EWMA/GARCH, DM and block intervals | VAR reference, variance recursions, prefix invariance and paired losses |
| 11D | IV/2SLS, common-date DiD and event studies, local projections | Structural residuals, group contrasts and known shock responses |
| 11E | Cutoff-bounded datasets, factor study CLI, CSV and JSON reports | Untouched test period by default, independent prediction grid, offline snapshot run |

## Phase 10.5 — Real market and economic data (implemented)

See the [reproduction guide](real_data.md) for archives, timing conventions and
measured results. Tiingo, SEC and FRED were checked online on bounded samples.
The [historical data pilot](history_pilot.md) also checks a single NYSE
suspension and exit notice. Broad historical membership, exit proceeds,
dated industry classifications and pre-announcement consensus still require
external inputs.

| Step | Deliverable | Acceptance check |
| --- | --- | --- |
| 10.5A | Tiingo verification CLI | Distinguish synthetic, archived and live checks. Reconcile a replay end to end. |
| 10.5B | Dated constituents, security identities, ticker changes and delistings | Reconstruct a past universe including exits. Distinguish unknown proceeds from a zero payout. |
| 10.5C | SEC EDGAR filings and XBRL normalization | Retain accession, units, fiscal periods and amendments. Reconcile single quarters with reported totals using only then-known versions. |
| 10.5D | Shares outstanding, market cap, valuation and dated industry membership | Reconcile split bases. Future classifications and revised shares must leave earlier exposures unchanged. |
| 10.5E | FRED and ALFRED series adapters | Replay an original estimate and a revision from archived vintages. |
| 10.5F | Macro release and availability model | Separate reference period, release instant, provider availability and ingestion. Treat dates without release times conservatively. |
| 10.5G | Treasury yields and curve inputs | Store tenor, units, compounding, day count, quote type and provenance. Verify reconstruction against a dated fixture. |
| 10.5H | Economic event calendar and consensus snapshots | Align time zones, holidays and release surprises. Reject consensus recorded after the announcement. |
| 10.5I | Reproducible real-data study and scale tests | Publish local coverage, missingness, runtime, memory and reconciliation diagnostics. State unresolved selection bias. |

## Research and engineering sequence

The table defines scope. Use the [execution sequence](#execution-sequence)
for the order across tracks. Phase 13 owns factor discovery, Phase 15 owns
account mechanics and Phase 22 owns paper brokerage.

| Phase | Scope | First verifiable result |
| --- | --- | --- |
| 15 · Instruments, accounts and execution | Stable instrument IDs, venue calendars, currencies, multipliers, margin, borrowing, liquidation, pairs, linked orders and partial fills | Keep stock replay unchanged. Reconcile a futures roll, variation margin and an order with multiple fills and a cancellation. |
| 16 · Q pricing and derivatives | Shared stochastic analysis, curves, futures, options, calibration, implied volatility surfaces, Greeks, exercise, assignment and settlement | Verify parity, bounds, analytic benchmarks, repricing errors and a complete option lifecycle. |
| 17 · Stochastic control and dynamic portfolio choice | Individual consumption, investment and hedging under P with CRRA and Epstein–Zin preferences | Recover the Merton solution, verify numerical convergence and reconcile a discretized policy against the account ledger. |
| 18 · Joint P/Q research | Variance and term premia, scenario revaluation and nonlinear portfolio risk | Compare matched-horizon P and Q variance estimates, then reconcile scenario P&L including hedges, cash flows and costs. |
| 19 · Native infrastructure | Optional C++20 library, Python bindings, typed tick data, venue sequence handling and replay benchmarks | [Implemented](ticks.md). Match a Python reference event by event. Record throughput, memory and latency distributions on fixed inputs. |
| 20 · Market microstructure | Trades and L1, then L2/MBP and L3/MBO, order flow, independent event scheduler, latency, queues and partial fills | [Implemented](interactive.md). Rebuild a book across a gap and recovery. Verify that local observations never anticipate exchange events. |
| 21 · Advanced ML and multi-strategy research | Boosted trees, tuning, PyTorch sequence models, neural SDFs, order-book models, [reinforcement learning](#reinforcement-learning-in-phase-21), strategy accounting and capital allocation | [Verified](#phase-21-research-sequence). Compare against frozen baselines on identical splits and costs. Reconcile individual strategy books with the net account. |
| 22 · Paper trading and operations | Streaming inputs, broker adapters, order reconciliation, monitoring, recovery and deployment | [Verified locally](paper.md). Demonstrate restart, duplicate notification handling, stale-feed detection and reconciliation in a paper account. Live deployment requires a separate explicit decision. |
| 23 · Historical data and account integrity | Precision, issuer events, durable accounts, historical membership and replay | [Verified locally](#phase-23-acceptance). Reconciled every date on the three-stock snapshot. |
| 24 · Empirical asset pricing | Broader dated cross-sections, factor replication, out-of-sample risk prices | [Verified](empirical_pricing.md). Replicated the annual reference and monthly SMB/HML. Compared risk prices on 605 common months and 49 held-out industries. |
| 25 · Statistical reliability | Extend Phase 13 with probability of backtest overfitting and deflated Sharpe ratio diagnostics | [Verified](reliability.md). Replayed 12 candidates, tested both nulls on 500 paths each and sealed the final fifth. |
| 26 · Costs and capacity | Liquidity, impact, borrow availability and financing | [Verified offline](capacity.md). Reconciled 540 accounts per input at nine sizes. Dated capacity remains unknown without stock loan terms. |
| 27 · Multi-strategy operation | Dynamic allocation, risk budgets, stress and failure detection | [Verified offline](strategy_operation.md). Reconciled 64 synthetic and eight historical accounts under matched shocks and compared fixed and dynamic alarms. |
| 28 · Extended paper operation | Scheduled supervisors, authorization renewal, external paper adapters, monitoring and disaster recovery | [Verified offline](paper_supervision.md). Fenced working orders through a three-session outage and restored a pinned backup. [Read-only paper confirmations](external_paper.md) exercised with fixtures only. |
| 29–30 · Accounts and analysis | Dated statements, classification and returns | [Reconciled](issuer_accounts.md) original and amended journals and 190 annual flows across five archived issuers. |
| 31 · Forecasts | Direct and linked quarterly CFO | [Scored](issuer_forecast.md) matched first releases at two horizons. Product inputs are synthetic. |
| 32–33 · Valuation and policy | Enterprise and common equity claims, capital budgeting and payout | [Verified](corporate_valuation.md) a target leverage valuation and reconciled seven financing cases. |
| 34–35 · Data and model reuse | Dated inputs, units and model snapshots | [Replayed](integration.md) two providers and [restored](reference_models.md) a fitted posterior. |
| 36–37 · Forecasts and prices | Operating plans, implied margins and joint return scenarios | [Reconciled](integration.md#operating-forecasts) cash and credit. Checked first releases, repricing and probabilistic scores. |
| 38–39 · Investment and protection | Account intents, stock and option budgets | [Tested](integrated_investment.md) withdrawals of authority, partial fills, basis risk and settlement. |
| 40–41 · Control and execution | Finite-horizon decisions and liquidity feedback | [Compared](integrated_investment.md#phase-40--does-another-decision-date-help) seven policies on 64 paths. Checked execution under fixed orders and feedback. |
| 42 · Transfer and validation | An external project using installed APIs | [Replayed](research_evidence.md#monetary-policy-and-market-execution) 11 specifications and changed the business to subscriptions. |
| 43 · Model lifecycle | Dated solves and changed estimation windows | [Restored](reference_models.md#changing-the-research-design) custom equilibria and posterior covariances. |
| 44 · Statistical inference | Nonlinear, simulated and likelihood estimators | [Checked](professional_inference.md) identification, inference and numerical boundaries. |
| 45 · Calibration data | Survey uncertainty and terminal observations | [Combined](calibration_inputs.md) five implicates with 999 replicate weights. |
| 46 · Conditional pricing | Two-pass prices and discount factors | [Compared](professional_pricing_factors.md) matched errors on US industry portfolios. |
| 47 · Issuer analysis | Comparable fiscal periods and financing | [Reconciled](professional_issuers.md) same-day amendments and scored first reports. |
| 48 · Financial mathematics | Rare payoffs, dated claims and hedging | [Measured](professional_pricing.md) interval coverage and independent pricing errors. |
| 49 · Portfolio decisions | Posterior uncertainty, funding and adaptive control | [Reconciled](professional_portfolios.md) cash, costs and terminal shortfalls. |
| 50 · Market execution | Queue exposure, impact and optimal schedules | [Checked](professional_execution.md) synthetic schedules and partial historical trades separately. |
| 51 · Replication and transfer | Academic controls and a user project | [Rebuilt](replication.md) dated estimates with an installed wheel and verified settlement. |
| 52 · Research facts | Study output and evidence | [Bound](claims.md) inputs and specifications to computed results, including the fitted two-way IV covariance. |
| 53 · Decision clocks | Execution and labels | [Checked](decision_audit.md) signal, sizing, match, receipt and settlement separately. |
| 54 · Method discovery | Model catalog and public imports | [Indexed](capabilities.md) selected methods with examples, restrictions and runtime checks. |
| 55 · Economic relationships | Dated quantities and assumptions | [Compared](relationships.md) conditional links and rejected incompatible rates, cash flows and measures. |
| 56 · Numerical verification | Independent formulas and identities | [Challenged](verification.md) eight areas with positive and negative controls. |
| 57 · Settlement | Two statement conventions | [Reconciled](settlement.md) cash obligations, delayed dividends and FX at dated marks. Existing accounts keep their settlement rules. |
| 58 · Transfer and review | Installed methods, compatibility and independent checks | [Exercised](cycle_six_review.md) user extensions, the flagship and [ten teaching paths](teaching.md). |

### Phase 23 acceptance

Use [account and evidence boundaries](architecture.md#persistent-accounts-and-research-evidence).
The three selected survivors provide an accounting fixture. Broader empirical
claims need separately sourced histories, including exits and their coverage.

| Step | Acceptance |
| --- | --- |
| 23A · Quote and monetary precision | [Verified](paper_market.md). All 4,518 historical quotes round-tripped, including 228 with sub-cent precision. Commission units and overflow checks preserve the Phase 22 interface. |
| 23B · Corporate actions and exits | [Verified](paper_settlement.md). Settle prior-share dividends, exact splits, partial fills, suspension and terminal proceeds. Unknown recovery keeps the claim unpriced until confirmation. |
| 23C · Persistent paper accounts | [Verified](paper_accounts.md). Keep positions across short tasks. Confirmed independent expiry, replay, concurrent stops, rollback detection with an anchor and price-gap controls. |
| 23D · Historical universes | [Verified](historical_universe.md). Mapped 2,259 historical quotes by ID and checked 1,721 member-days. [Paper delivery](paper_securities.md) uses the same dated facts. The three survivors cover only part of the index. |
| 23E · Three-way replay | [Verified](account_integrity.md). Matched exact daily cash, fees, shares and NAV on 753 sessions and 25 actions for two historical paths. Both survived reattachment. Maximum daily engine NAV error was below USD 8.74e−11. |

The [language decisions](architecture.md#languages-and-dependencies) keep Python
as the entry point, select Julia for computational economics and reserve C++20
for measured bottlenecks. Test the existing Python workflows without Julia
or compiled project extensions.

### Computational economics with Julia

**CE1–CE28 implemented.** The numbers group related work.
CE4 preceded CE3 because its discrete-time DSGE methods did not depend on 17D.

**CE1 · Julia integration.** [Automated the Phase 14E check](economics.md#ce1) across the
[Python and Julia process boundary](architecture.md#python-and-julia-process-boundary).
A clean depot reproduced the synthetic IV slope within `6.27e-14` (limit `1e-10`).
The bridge checks units, cutoff, keyed residuals and solver failures offline.

| Step | Inputs | Deliverable and acceptance check |
| --- | --- | --- |
| CE2 · Discrete-time households | CE1 | [Implemented](economics.md#ce2). Replicated QuantEcon and compared VFI and EGM on two grids against Python policy, distribution and clearing checks. |
| CE3 · Continuous-time Huggett and Aiyagari | CE1, 17D numerical methods | [Implemented](economics.md#ce3). Checked borrowing constraints, Euler errors, stationary and transient KFE, market clearing and independent space/time refinement. |
| CE4 · RBC and representative-agent New Keynesian DSGE | CE1 | [Implemented](economics.md#ce4). Checked steady state, determinacy and the quadratic scaling of linearization errors under matched shocks. |
| CE5 · HANK | CE2, CE4 | [Implemented](economics.md#ce5). Checked one- and two-asset sequence-space responses, constrained portfolio choices, budgets, markets and six consumption channels against independent derivatives and nonlinear perturbations. |
| CE6 · Structural estimation | 11, 14, CE4, then CE5 for heterogeneous households | [Implemented](economics.md#ce6). Checked measurement, identification and Gaussian likelihood, recovered shock dynamics in RBC and finite HANK responses, compared priors and replayed GDP first releases against a frozen AR(1). |
| CE7 · General equilibrium asset pricing | 12, 17B, CE2, CE6 for estimated scenarios | [Implemented](equilibrium.md). See the [pricing benchmarks](#ce7-general-equilibrium-asset-pricing). Check optimality, clearing and pricing errors separately from investor welfare. |
| CE8 · Mean field games | CE1, 17D | [Implemented](crowding.md). Solve a crowding game with aggregate price impact. Recover independent controls at zero interaction. Check the population fixed point and gains from unilateral deviations before comparing finite populations in Phases 20–21. |
| CE9 · Corporate investment | CE2, 24 | [Verified](investment.md). Checked capital, owner cash flows, the unconstrained policy and shadow values across 12 synthetic firm designs. |
| CE10 · Asset demand | 14E, CE7–9 | [Verified](asset_demand.md). Recovered two CES elasticities, blocked weak and invalid designs and reconciled eleven synthetic market scenarios. |
| CE11 · Information and liquidity | 14, 20, CE10 | [Verified](liquidity.md). Recovered symmetric information, conditional prices and dealer transfers at 126 nodes. Checked four auctions and [historical spreads](taq_spreads.md) separately. |
| CE12 · Macro-finance | CE5–7, CE10 | [Verified](macro_finance.md). Reconciled portfolios and policy responses on 15 matched paths and checked [SCF exposure](survey_exposure.md) separately. |
| CE13 · Structural inference | CE6, CE9–12 | [Verified](structural_inference.md). Compared simulated moments, indirect inference and two priors across five designs with 500 repetitions each. |
| CE14 · Empirical structural validation | CE13, 24, 27 | [Verified offline](empirical_validation.md). Paired frozen GDP forecasts over 25 quarters. Both the error and synthetic welfare difference intervals included zero. |
| CE15 · Industrial organization | 11, 14E, 31 | [Verified](product_market.md) pricing, entry, pass-through and issuer aggregation. Checked demand and supply against PyBLP. |
| CE16 · Dynamic firms | CE9, 33 | [Verified](dynamic_firm.md) a competitive lending model and recovered the equity-only control under grid refinement. |
| CE17 · Production pricing | CE7, CE16, 32 | [Verified](production_pricing.md) firm and household optimality and replicated a held-out claim. |
| CE18 · Model reuse | 35, CE2, CE5, CE14 | [Checked](reference_models.md) equilibria, a survey income calibration and 25 forecasts under each of two GDP priors. |
| CE19 · Household demand | CE15, CE18, 36 | [Verified](transmission.md) substitution, affordability and the homogeneous limit. |
| CE20 · Operating decisions | CE16, CE19 | [Verified](transmission.md) inventory choices and capacity constraints. Checked unilateral pricing deviations in 32 subgames. |
| CE21 · Valuation channels | CE17, CE20, 37 | [Reconciled](transmission.md) news about cash flows and discount rates and compared claims under common assumptions. |
| CE22 · Heterogeneous households | CE2, 44 | [Checked](heterogeneous.md) stationary saving and retirement policies with independent budgets and distributions. |
| CE23 · Structural inference | CE6, CE14, 43 | [Compared](structural_nk.md) a three-shock quarterly model with a VAR on matched releases. |
| CE24 · Distributional policy | CE22, CE5 | [Compared](heterogeneous_policy.md) sequence-space derivatives with nonlinear paths. |
| CE25 · US references | 43–46, CE22–24 | [Rebuilt](us_editions.md) dated records for household moments, calibrated economies, macro forecasts and factor pricing. |
| CE26 · Demand and finance | CE15–17, 47 | [Verified](professional_io.md) mixed logit recovery, ownership, participation, grid sensitivity and claim spanning. |
| CE27 · Policy experiments | CE24, 52 | [Inverted](policy_experiment.md) a rule for a realized yield and reconciled group responses. |
| CE28 · Institutional transfer | CE24, CE27 | [Recomputed](calibration_transfer.md) steady states and checked order dependence in counterfactual attribution. |

For the economic benchmarks, predeclare residual norms and tolerances. Report
accuracy alongside cold start, repeated solve time, transfer cost and peak
memory on fixed inputs. A discrete-time and a continuous-time economy need
consistent rate conventions and shock processes before comparing their limits.
Measure discretization error separately from differences between languages.
See [model and library choices](economics.md#计算经济学工具选型) and the
[equilibrium conditions](architecture.md#structural-macroeconomics-and-mean-field-games).

### LLM agent engineering

**LLM1–LLM29 implemented with partial LLM2 client coverage.** The [engineering guide](llm_agents.md) defines the mission,
evaluation tasks and permissions. The first tools use Phase 13's synthetic experiment.
Every step includes evaluation, traceability, permissions, cost and failure
handling. LLM7 expands the benchmark suite. External client installations
are independent of the self-developed QFE Agent Harness (QAH).

| Step | Inputs | Deliverable and acceptance check |
| --- | --- | --- |
| LLM1 · Lab tools | 13 | [Implemented](llm_agents.md#本地研究工具). Typed operations, permissions, budgets, recovery and audit. Match six synthetic trials, including two expected failures. Reject holdout access. |
| LLM2 · External harnesses | LLM1 | [CLI, MCP and skills implemented](llm_agents.md#外部客户端). Discovery, execution, recovery, replay and denial verified via three SDK profiles and Codex App Server. [Antigravity CLI](validation.md#antigravity-cli) verified discovery and one read-only call. [Further checks remain open](#llm2--outstanding-native-client-verification). |
| LLM3 · Independent runtime | LLM1 | [Implemented](llm_agents.md#llm3). Scripted and local GGUF loops matched the CLI baseline. Tested permissions, budgets, retries and evidence checks. |
| LLM4 · Context and memory | LLM3 | [Implemented](llm_agents.md#llm4). Compared four bounded evidence views and tested revisions, isolation and retention of counterevidence and task limits. |
| LLM5 · Durable missions | LLM3–4 | [Implemented](llm_agents.md#llm5). Recovered committed effects across worker loss and checked cancellation, expiry, concurrent resume and CLI/MCP reconnection. |
| LLM6 · Autonomous research | LLM5, 13 | [Implemented](llm_agents.md#llm6). Preregistered a primary, replayed all six trials, verified budgets and the sealed holdout, and rejected unsupported claims. |
| LLM7 · Evaluation and optimization | LLM6, LLM2 for external comparisons | [Implemented](llm_agents.md#llm7). Compared deterministic, minimal and QAH runs, two ablations and three SDK profiles. This comparison excluded native client inference. |
| LLM8 · Event-driven missions | LLM5–7 | [Implemented](llm_agents.md#llm8). Replay a dated release, duplicate notification, correction and stale event. Wake the right mission once per eligible event and honor limits. |
| LLM9 · Multi-LLM-agent coordination | LLM7–8 | [Verified](llm_agents.md#llm9). Compare isolated research and review roles with one LLM agent at equal budget. Audit handoffs, conflicting evidence and reviewer independence. |
| LLM10 · Portfolio management | LLM7–8, 21D | [Verified](llm_agents.md#llm10). Submit bounded portfolio intents in simulation. Verify independent optimization, risk rejection, cost attribution and ledger parity against fixed rules. |
| LLM11 · Autonomous paper operations | LLM10, 22 | [Verified locally](llm_agents.md#llm11). Run an authorized paper mission through a disconnect, unknown order outcome, restart and stop. Reconcile broker and local records without duplicate orders. Exclude live routing. |
| LLM12 · Model and harness benchmark | LLM7, LLM11 | [Verified locally](llm_agents.md#llm12). Matched 36 direct and QAH pairs over two repetitions. Neither local model completed a whole path in compliance. Native LLM2 coverage remains partial. |
| LLM13 · Long-term memory | LLM4, 25 | [Verified locally](evidence_memory.md). Retrieved 6/6 citations and 2/2 adverse results. Rejected all seven prohibited references. |
| LLM14 · Literature and hypotheses | LLM13 | [Verified locally](literature.md). Bound two abstracts to a fixed, unscored declaration. Both models failed the complete proposal check. |
| LLM15 · Isolated code execution | LLM14 | [Verified locally](research_code.md). Enforced numerical isolation and cleanup. Both models failed generation and repair. |
| LLM16 · Factor discovery | 13, 25, LLM15 | [Verified locally](agent_discovery.md). Replayed all 72 trials, including six failures. Checked daily evidence and fresh samples separately. |
| LLM17 · Research teams | LLM9, LLM16 | [Verified locally](research_teams.md). Compared arbitration, failures and recovery with one worker at equal calls and tokens. No gain on either local model. |
| LLM18 · Autonomous paper management | 28, LLM17 | [Verified offline](paper_management.md). Reconciled twelve 252-session accounts through drift, outages, revocation and handover. Both models missed all defensive actions. Live deployment requires a separate decision. |
| LLM19 · Fundamental research | 29–32, LLM5, LLM9 | [Verified offline](issuer_mission.md). The script passed six issuer exercises. Neither local model produced an approved report. |
| LLM20 · Shared research tools | 34–37, LLM19 | [Compared](integrated_agents.md) ten read-only operations across Python and two MCP SDK modes. |
| LLM21 · Integrated missions | 38, LLM20 | [Verified](integrated_agents.md) review, denial and recovery on dated research proposals. |
| LLM22 · Matched evaluation | 41, LLM21 | [Scored](integrated_agents.md#what-passed-review) six synthetic cases per arm. Neither local model produced an approved order. |
| LLM23 · Model selection | 43, CE25 | [Checked](model_missions.md) model discovery by question, level, date, period and jurisdiction. |
| LLM24 · Calibration and estimation | 44, CE22, LLM23 | [Replayed](model_missions.md) bounded tasks with one solver receipt and explicit research authority. |
| LLM25 · Scientific review | LLM24 | [Scored](model_missions.md) paired claims and separated analyst verdicts from independent vetoes. |
| LLM26 · Progressive discovery | 54 | [Shared](capabilities.md) method information across Python, CLI, MCP, skills and QAH. |
| LLM27 · Research design | 55, 56 | [Reviewed](research_design.md) prerequisites for a minimal design, escalation or abstention. |
| LLM28 · Research recovery | LLM13, LLM27 | [Reconciled](recovery.md) local evidence receipts across process loss without granting access to other actions. |
| LLM29 · Research evaluation | 58 | [Separated](agent_research_review.md) deterministic checks from a small synthetic external-client comparison. |

### Shared stochastic analysis for Phases 16 and 17

**16A–16D implemented.** The [offline European study](derivatives.md#reproduce-the-benchmark)
uses the [shared numerical tools](architecture.md#shared-stochastic-analysis).
It reproduces correlated Brownian increments, checks analytic P moments and
tests the discounted stock martingale under Q. For a non-dividend-paying
stock with constant coefficients it compares European Monte Carlo and
finite-difference prices to Black–Scholes, varying path count, space and
time resolution separately. Phase 17 reuses the numerical tools with
controlled wealth dynamics and its own objective.

| Step | First acceptance check |
| --- | --- |
| 16B · Curves and forwards | [Implemented](derivatives.md#curves-and-forwards). Bootstrapped dated par quotes and reconciled carry and daily versus terminal cash flows with 15C. |
| 16C · Options and calibration | [Implemented](derivatives.md#dated-european-surface). Checked static bounds, parity, sensitivities and strike holdout on a dated synthetic chain. |
| 16D · Lifecycle | [Implemented](derivatives.md#european-lifecycle). Audited premiums, stock hedges, exercise, assignment, expiry and delivery against a hand-priced covered call. |

### Phase 17 — Stochastic control and dynamic portfolio choice

Start with a price-taking [individual investor](architecture.md#individual-portfolio-choice).
The Merton reference assumes frictionless continuous trading, a constant short
rate r, constant expected returns μ under P and a positive definite return
covariance matrix Σ. Use the same time units for all three. Apply account
constraints and execution timing explicitly when translating a policy to replay.
Define observations, admissible actions, objectives and policy evaluation
independently of the solver so [learned policies](architecture.md#stochastic-control-and-reinforcement-learning)
can use these benchmarks later.

| Step | Scope | Acceptance check |
| --- | --- | --- |
| 17A | Market states, wealth dynamics and admissible controls | [Implemented](control.md#17a). Reconciled zero consumption and withdrawals, including rejection after a price gap. |
| 17B | Consumption, bequests, discounting and recursive preferences | [Implemented](control.md#17b). Verified the additive restriction, independent γ and ψ, and continuous flow limit. Reject logarithmic and unit-elasticity limits. |
| 17C | Single- and multi-asset Merton benchmarks | [Implemented](control.md#17c). Verified finite-horizon consumption, one-asset reduction, portfolio and consumption first-order conditions and HJB identity. |
| 17D | Dynamic programming, HJB equations and finite differences | [Implemented](control.md#17d). Verified homogeneous boundaries, residuals, grid convergence to 17C and recursive/additive agreement. |
| 17E | Stochastic investment opportunities and intertemporal hedging | [Implemented](control.md#17e). Solved the correlated predictor HJB and verified zero hedging and constant-opportunity limits. |
| 17F | Trading costs, borrowing and portfolio constraints | [Implemented](control.md#17f). Verified no-trade bands, gross and credit limits, cash identities and the constrained zero-cost limit. |
| 17G | Incomplete markets, labor income and liabilities | [Implemented](control.md#17g). Varied joint shocks on a nonanticipating income tree, measured funding gaps and verified recovery of 17F without flows. |
| 17H | Event-driven policy replay | [Implemented](control.md#17h). Reconciled marked holdings, later opens, withdrawals, financing, fees, cash and NAV. Attributed frequency, execution and cost gaps. |

### CE7 general equilibrium asset pricing

[CE7](equilibrium.md) is implemented. Keep the Phase 17 price-taking investor
benchmark runnable independently. Advance through these pricing checks in order.

| Step | Acceptance check |
| --- | --- |
| CE7A · Lucas tree | [Verified](equilibrium.md). Recover the consumption-based benchmark price under a specified endowment process. |
| CE7B · Stochastic discount factor | [Verified](equilibrium.md). Reconcile Euler equations and aggregate asset supply with individual optimality. |
| CE7C · Epstein–Zin | [Verified](equilibrium.md). Recover the additive limit and vary risk aversion and substitution separately. |
| CE7D · Long-run risks | [Verified](equilibrium.md). Attribute conditional premia to specified shocks and check the zero-persistence benchmark. |
| CE7E · Heterogeneous agents | [Verified](equilibrium.md). Reconcile household portfolios and prices under incomplete markets and binding constraints. |
| CE7F · Empirical comparison | [Verified](equilibrium.md). Use Phase 12 diagnostics on held-out dates and compare a structural SDF with a frozen empirical one. |

### Phase 18 — Joint P/Q research

[Phase 18](joint.md) is implemented. Phase 14 can supply dated states and empirical benchmarks. The
[Julia research track](#computational-economics-with-julia) can supply structural
scenarios for [equilibrium pricing](architecture.md#general-equilibrium-asset-pricing).
Phase 17 can run independently with estimated P dynamics. In Phase 18, compare
an equilibrium model's conditional premia or scenarios with a simple P baseline.
Check market clearing and agent optimality, then use Phase 12 pricing diagnostics
where applicable. Freeze both forecasting rules before comparing the same
investor's policies on held-out dates. Report forecast accuracy and net welfare
separately from pricing fit.

| Step | First acceptance check |
| --- | --- |
| 18A · Variance and term premia | [Verified](joint.md). Align P forecasts and Q prices by horizon, units, calendar and information cutoff. |
| 18B · Scenario revaluation | [Verified](joint.md). Mark under Q along P paths and reconcile nonlinear portfolio P&L including all cash flows exactly once. |
| 18C · Structural scenarios | [Verified](joint.md). Use CE6–7 scenarios for the matched comparison above. Record pricing, forecasting and welfare results separately. |

### Phase 20 — Market microstructure

| Step | First acceptance check |
| --- | --- |
| 20A · Historical replay | [Verified](book_replay.md). Reconstruct trades and L1, then L2 and L3 books. Match snapshots and detect sequence gaps. |
| 20B · Order handling | [Verified](venue.md). Test deterministic event ties, latency, queues, partial fills and the trader's delayed information set. |
| 20C · Interactive markets | [Verified](interactive.md). Compare fixed and adaptive traders under common shocks. Check the CE8 benchmark and separate endogenous market impact from historical replay. |

### Phase 21 research sequence

| Step | First acceptance check |
| --- | --- |
| 21A · Predictive models | [Verified](advanced_models.md). Compare tuned boosted trees, sequence models and order-book features on matched splits and costs. Assess neural SDF pricing errors separately. |
| 21B · Reinforcement learning | Verified. Follow the [control and learning benchmarks](#reinforcement-learning-in-phase-21) from a known optimum to hedging, execution and offline evaluation. |
| 21C · Multi-agent markets | [Verified](learning_competition.md). Compare policies in 20C against fixed opponents and CE8. Test unilateral gains before claiming equilibrium. |
| 21D · Multi-strategy accounts | [Verified](strategy_books.md). Reconcile individual books, net exposure and shared costs. Compare capital allocation with frozen weights. |

### Reinforcement learning in Phase 21

Start with a small control problem where the optimal policy is known. Add
complexity only after measuring the policy and welfare gaps on unseen paths.
Use Phase 13 for factor proposals, Phase 15 for accounts and orders, Phases
16–18 for pricing and control, and Phase 20 for order-book interaction.
Benchmark batched simulation against the Python reference before using Phase 19
native kernels. Verify identical event ordering, observations and ledger entries.

| Research task | First acceptance check |
| --- | --- |
| Dynamic programming and learning | [Verified](learning_basics.md). Solve a finite-horizon Markov decision process (MDP) by backward induction. Check temporal-difference evaluation and Q-learning against exact values. Hide a state variable and verify it stays out of observations and action masks. |
| Policy gradients and actor–critic methods | [Verified](learning_basics.md). Check a policy gradient against finite differences. Compare PPO and SAC on a bounded continuous action problem with matched interaction budgets and explicit regularization. |
| [Continuous-time RL](https://arxiv.org/abs/2111.11232) | [Verified](learning_control.md). Test martingale conditions for a known value function. Recover Phase 17C weights and consumption under matching assumptions, then compare with 17D as the time grid is refined. |
| [Deep hedging](https://arxiv.org/abs/1802.03042) | [Verified](learning_control.md). Compare a differentiable policy optimizer and an RL hedge with discrete delta hedging on identical P paths and Q marks. Reconcile terminal losses, trading costs and tail risk through settlement. |
| Execution and routing | [Verified](learning_execution.md). Fix parent quantity, side and deadline. Compare shortfall and completion with TWAP and a VWAP schedule based on then-available volume forecasts. Account for unfilled quantity and stress latency and impact. |
| Market making | [Verified](learning_execution.md). Compare quotes with an Avellaneda–Stoikov benchmark under matched assumptions. Attribute net P&L to spread capture, inventory moves and fees. Stress queue position and adverse selection. |
| Risk-sensitive portfolio choice | [Verified](learning_control.md). Check feasibility and consumption-equivalent welfare against Phase 17 under costs, stochastic income and liabilities. Vary risk aversion and substitution separately. Test recursive utility at the additive limit. |
| Offline RL and off-policy evaluation | [Verified](learning_basics.md). Train [implicit Q-learning (IQL)](https://arxiv.org/abs/2110.06169) and [conservative Q-learning (CQL)](https://arxiv.org/abs/2006.04779) policies on fixed simulation logs. Compare off-policy estimates with independent rollouts. Withhold estimates when action coverage is insufficient. |
| [Formulaic factor discovery](https://arxiv.org/abs/2306.12964) | [Verified](learning_factors.md). Compare the learned generator with Phase 13C at equal search budgets. Reproduce the entire adaptive search on noise to measure false discoveries. Changing test data must leave the proposals unchanged. |
| Multi-agent markets | [Verified](learning_competition.md). Compare fixed and adaptive opponents under common exogenous shocks. Measure price discovery, liquidity and inventory. Test profitable unilateral deviations before making equilibrium claims. |

Predeclare the objective, constraints, baselines, training budget, seeds and
selection rule. Freeze the policy or walk-forward update rule before opening
the holdout. Use matched information, dates, costs and feasible actions. Report
variation across seeds separately from uncertainty across market paths. Include
failed runs and constraint violations. For allocation across strategies, compare
with fixed capital weights and reconcile the individual books to the net account
after shared costs.

## Validation

See the [dated validation record](validation.md) for tested revisions, environments,
numerical checks and outstanding limitations. Use the [current test instructions](publishing.md#validation)
to verify a new checkout.

## Implementation record

### Implemented in v0.1.0

- Original component roles and four event types, packaged with a CLI.
- Named-column standard/HFT CSV adapters, UTC timestamps, date filtering,
  intersection/strict alignment, and warm-up bars.
- One strategy trading multiple equities in a long-only, single-currency cash account.
- Buy-and-hold and moving-average strategies with full-window checks and fill-driven state.
- Full market-order fills at the next open, fixed basis-point slippage,
  and per-share commissions with a minimum fee.
- Cash reservations, gap-time revalidation, per-symbol weight limits, and order history.
- Fill-price accounting, consistent equity, idempotent fills, and end-of-data cleanup.
- Full-precision metrics, relative drawdowns, an initial equity baseline,
  and explicit handling of undefined Sharpe ratios.
- Non-overwriting exports and sequential parameter sweeps with isolated state.
- Synthetic, hand-checkable data and automated acceptance tests.

### Implemented additions in 0.2.0

These additions shipped in the [first QFE Infra release](validation.md#public-release-020).

- Optional PostgreSQL 16 storage with versioned schema migrations.
- Validated raw daily OHLCV, exact-decimal ingestion, transactional writes,
  identical-repeat detection, and rejection of conflicting historical prices.
- Scoped queries and new CSV snapshots with provenance manifests and file hashes.
- Single-symbol Tiingo downloads and sequential stock list updates, original-response
  archives, bounded retries, and transactional storage of reported dividends and splits.
- Gap planning, per-run HTTP budgets, request pacing and resumable updates
  with per-range status reports.
- Format 2 daily snapshots, prior-share cash dividends, whole-share splits,
  split order cancellations and point-in-time moving-average adjustments.
- Optional XNYS-based daily session checks and snapshot quality reports for
  XNYS, XNAS, ARCX and XASE.
- Offline data preparation with database-free replay.
- Phase 5A [daily research panels](universe.md) with dated membership and
  suspension changes, observed history and close-time eligibility filters.
- Phase 5B [factor engine](factors.md) with versioned definitions, an in-memory
  registry, five starter factors and a historical prefix comparison.
- Phase 5C [factor operators](factors.md#factor-operators) with rolling statistics,
  masked cross-sectional transforms, decay functions and numerical tests.
- Phases 5D–5G [research workflow](factors.md#full-research-workflow) with
  30 factors, cross-sectional preprocessing, immutable Parquet caches and
  multi-cutoff leakage checks on both raw and processed data.
- Phase 6 [factor evaluation](research.md) with forward returns, purged splits,
  daily IC and Rank IC, quantile spreads, horizon comparisons, stability,
  turnover, training-only redundancy screening and offline reports.
- Phases 7A–7B [multi-factor scoring and Top-K targets](allocation.md) with signed weights,
  daily scaling, minimum factor coverage, cash reserves and position caps.
- Phase 7C [target order sizing](allocation.md#from-targets-to-trades) with
  pending-order checks, lot rounding and estimated transaction costs.
- Phase 7D [target execution](allocation.md#executing-a-batch) with additions,
  reductions, sell-first matching and opening cash checks.
- Phase 7E [daily union replay](universe.md#daily-union-replay) with explicit calendars,
  dated membership, suspension and delisting controls, and a session audit.
- Phase 7F [periodic targets](allocation.md#periodic-rebalancing) on daily,
  weekly and monthly schedules with per-batch turnover limits, actual fill
  attribution and execution cost comparisons.
- Phase 7G [portfolio comparisons](comparison.md) with a matched equal-weight
  benchmark, independently checked daily ledgers and an offline report.
- Phase 8A [ML datasets](ml.md) with separate prediction inputs, purged
  time splits, sample audits and as-of label maturity checks.
- Phase 8B–8G [prediction studies](ml.md) with linear and tree models,
  training-only scaling, validation selection, rolling refits, versioned
  artifacts and matched out-of-sample account comparisons.
- Phase 9 [point-in-time fundamentals](fundamentals.md) with versioned USD
  statements, PostgreSQL and CSV round trips, historical filing lineage,
  and eleven financial factors for research, prediction and portfolio replay.
- Phase 10 [portfolio risk and optimization](risk.md) with trailing covariance,
  exposure analysis, minimum variance, risk parity, mean-variance optimization,
  joint constraints, matched replays and realized risk attribution.
- Phase 10.5 [market and economic data](real_data.md) with archived provider responses,
  dated security and macro facts, Treasury inputs, event surprises and a measured replay.
- Phase 11 [econometrics](econometrics.md) with aligned regression, panel,
  forecasting and causal-design tools and a separate validation study.
- Phase 12 [empirical asset pricing](asset_pricing.md) with two-pass premia,
  spanning, two-step GMM, linear SDFs and held-out pricing tests.
- Phase 13 [experiments and discovery](experiments.md) with predeclared trials,
  versioned inputs, resumable execution, typed expressions, bounded search,
  multiple testing, rolling validation and frozen holdout replay.
- Phase 14 [economic research](economics.md) with vintage nowcasts, state-dependent
  policy responses, firm margins, investor demand and information asymmetry.
- Phase 15A [dated instruments](backtesting.md#dated-instruments) with point-in-time
  contract lookup and a checked daily equity replay.
- Phase 15B [synthetic USD futures](backtesting.md#settlement-and-margin-inputs)
  with two expiries and a fixed-position variation margin check.
- Phase 15C–15F [account replays](backtesting.md#futures-account) with dated futures clearing,
  equity financing and liquidation, order revisions, partial fills and linked orders.
- Phase 16A [shared diffusions and European pricing](derivatives.md) with reproducible
  increments, P/Q checks and separate Monte Carlo and finite-difference convergence studies.
- Phase 16B–16D [discount curves, strike holdout and European settlement](derivatives.md#curves-and-forwards).
- Phase 17A–17D [individual control](control.md) with recursive utility, Merton and implicit HJB policies.
- Phase 17E–17H [predictors, costs, labor income and event-driven execution](control.md#17e).
- Phase 18A–18C [P/Q research](joint.md) with matched premia, hedged revaluation and paired investor policies.
- Phase 19 [typed tick batches](ticks.md) with a Python reference and an optional C++20 sequence scanner.
- Phase 20A [normalized historical replay](book_replay.md) with snapshot recovery and receive-time order flow.
- Phase 20B [synthetic venue](venue.md) with FIFO queues, partial fills and independently delayed market and private information.
- Phase 20C [interactive books and finite populations](interactive.md) with paired shocks and a CE8 comparison.
- Phase 21A [boosting, GRU and neural SDF](advanced_models.md) on two independent synthetic samples.
- Phase 21B [control and learning benchmarks](#reinforcement-learning-in-phase-21), including a
  [logged adaptive search](learning_factors.md) with full-search noise calibration.
- Phase 21C [policy deviations](learning_competition.md) against fixed and adaptive opponents in 20C and CE8.
- Phase 21D [strategy books](strategy_books.md) with shared execution, transfers and cost attribution.
- Phase 22 [paper feeds](paper_feed.md), [local broker](paper_broker.md) and [process transport](paper_transport.md).
- Phase 22 [operations](paper.md) with client recovery, independent account checks and a durable stop.
- Phase 23 [historical account integrity](account_integrity.md), with exact settlement, persistent accounts, dated membership and three-way replay.
- Phase 24 [portfolio replication and out-of-sample pricing](empirical_pricing.md) on a common monthly calendar.
- Phase 25 [search reliability](reliability.md) with preregistered PBO, deflated Sharpe, blocked selection and null controls.
- Phase 26 [costs and capacity](capacity.md) with frozen orders, size stresses, financing and implementation shortfall.
- Phase 27 [multi-strategy operation](strategy_operation.md) with risk budgets, shared shocks and capital-flow-adjusted alarms.
- Phase 28 [scheduled paper supervision](paper_supervision.md), grant rotation, exact-tip recovery and a separate read-only confirmation adapter.
- CE1 [isolated Julia solver](economics.md#ce1) with an independent synthetic IV check.
- CE2 [discrete households](economics.md#ce2) and CE4 [RBC and New Keynesian responses](economics.md#ce4).
- CE3 [continuous households](economics.md#ce3) with stationary and transient distribution checks.
- CE5 [life-cycle HANK](economics.md#ce5) with nonlinear path checks and channel attribution.
- CE6 [structural estimation](economics.md#ce6) with Bayesian shock recovery and dated GDP forecast comparisons.
- CE7 [equilibrium pricing](equilibrium.md) with recursive consumption claims, constrained households and held-out Euler errors.
- CE8 [trade crowding](crowding.md) with population consistency, unilateral deviation costs and a continuous limit.
- CE9 [firm investment and financing](investment.md) with a dynamic policy, independent constrained solve and shadow-value checks.
- CE10 [asset demand](asset_demand.md) with IV diagnostics, flow shocks, outside cash and fixed-supply clearing.
- CE11 [information and liquidity](liquidity.md) with sequential trades, a single auction and separate historical diagnostics.
- CE12 [macro-finance](macro_finance.md) with fixed and floating household exposures under matched policy innovations.
- CE13 [structural inference](structural_inference.md) with noisy order signs, identification diagnostics and repeated coverage.
- CE14 [empirical structural validation](empirical_validation.md) with common GDP vintages and separate fit, identification and welfare checks.
- LLM1 [offline research operations](llm_agents.md#本地研究工具) with versioned schemas,
  scoped authorization, persistent budgets, idempotent batches and a CLI comparison.
- LLM2 [client workspaces](llm_agents.md#外部客户端), shared MCP stdio and CLI tools,
  one skill, restart and denial checks and separate filesystem controls.
- LLM3 [bounded independent missions](llm_agents.md#llm3) with scripted and local model adapters.
- LLM4 [bounded evidence](llm_agents.md#llm4) and LLM5 [reconnectable missions](llm_agents.md#llm5).
- LLM6 [autonomous research](llm_agents.md#llm6) and LLM7 [evaluation and ablations](llm_agents.md#llm7).
- LLM8 [event-driven missions](llm_agents.md#llm8) with durable, bounded notification handling.
- LLM9 [independent review](llm_agents.md#llm9) with a common budget and verified handoff.
- LLM10 [simulated portfolio intents](llm_agents.md#llm10) with independent checks and full account replay.
- LLM11 [authorized paper missions](llm_agents.md#llm11) with lost replies, restart, replay and stop.
- LLM12 [model and harness benchmark](llm_agents.md#llm12) with fixed probes, two local GGUFs and independent settlement checks.
- LLM13 [dated memory](evidence_memory.md) with source verification, grants, revisions and conflicting evidence.
- LLM14 [literature and hypotheses](literature.md) with two abstracts, competing explanations and a single unscored registration.
- LLM15 [isolated numerical programs](research_code.md) with a separate execution grant, bounded inputs and one repair.
- LLM16 [factor discovery](agent_discovery.md) with equal budgets, paired samples, failures and independent refutation checks.
- LLM17 [research teams](research_teams.md) with bounded scheduling, blinded replication, adjudication and a matched single worker.
- LLM18 [autonomous paper management](paper_management.md) with grant-bound decisions, effect attribution and independent settlement checks.

### Implemented after 0.2.0

The [0.3.0 source](../CHANGELOG.md#030) includes these studies. Use the
matching source distribution and the dependencies listed in each guide.

- Phases 29–30 [issuer accounts](issuer_accounts.md) and Phase 31 [quarterly cash flows](issuer_forecast.md).
- Phases 32–33 [corporate valuation and financial policy](corporate_valuation.md) with separate claim ledgers.
- CE15 [product markets](product_market.md), CE16 [dynamic firms](dynamic_firm.md) and CE17 [production pricing](production_pricing.md).
- LLM19 [issuer research](issuer_mission.md) with filing cutoffs, claim review and recovery after interruption.
- Phases 34–37 [dated observations and forecasts](integration.md) and [reference models](reference_models.md).
- CE18–CE21 [household calibrations](reference_models.md), [operating decisions and conditional claim prices](transmission.md).
- Phases 38–41 [investment, protection, control and execution](integrated_investment.md).
- LLM20–LLM22 [read-only research operations and supervised evaluation](integrated_agents.md).
- Phase 42 [From Monetary Policy to Market Execution](../examples/monetary_policy_to_execution/README.md) with matched comparisons and a second industry.
- Phases 43–51, CE22–26 and LLM23–25 [model estimation and transfer](models/transfer.md) with [local US references](us_editions.md).

### Implemented after 0.3.0

The [0.4.0 source](../CHANGELOG.md#040) adds
[S10, Phases 52–58, CE27–28 and LLM26–29](cycle_six.md). See the
[architecture and transfer review](cycle_six_review.md) and the
[external observations](agent_research_review.md).

The initial data target is **US equities, USD, daily bars**. See the
[database guide](datasets.md) and [Tiingo guide](tiingo.md).
