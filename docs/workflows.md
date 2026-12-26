# Research workflows

Choose a command here. For model assumptions, parameter sources and tests,
see the [model index](models.md). To check a reported comparison against
its inputs and exported tables, see [research evidence](research_evidence.md).

To work outside this checkout, [copy a standalone project](getting_started.md#build-a-separate-research-project).
The [policy example](../examples/policy_to_portfolio/README.md) connects
household consumption, insurance pricing, a survey forecast, a portfolio
rule and the cash ledger. It runs with a wheel and the example's four files.

[Integrated research](#integrated-research) · [Issuer research](#issuer-research) · [Data and factor research](#data-and-factor-research) · [Estimation and asset pricing](#estimation-and-asset-pricing) · [Economic models and policy](#economic-models-and-policy) · [Learning and stochastic control](#learning-and-stochastic-control) · [Allocation and strategy operations](#allocation-and-strategy-operations) · [Execution and market simulation](#execution-and-market-simulation) · [LLM agents and research](#llm-agents-and-research) · [Account checks and paper trading](#account-checks-and-paper-trading)

Run these commands from the [checkout](getting_started.md#install-from-a-checkout)
with its environment active. Install the extras for a group with a command
such as `python -m pip install -e ".[research,ml]"`. Most individual tasks need
only a subset. Check the linked guides for exact inputs, [external resources](configuration.md),
assumptions and output files.

Commands with `--help` describe available operations. Some scripts import
helpers from their own directory, so use the invocation shown in the table.
The checkout contains synthetic examples. Supply private data separately for
historical studies.

## Choose and check a research design

These commands require the [cycle-six checkout](cycle_six.md). Keep its
revision with the results. The published 0.3.0 wheel predates these
workflows. Start with the base dependencies and add the extras shown.
All inputs in this table are synthetic.

| Question | Run from the checkout | What to examine |
| --- | --- | --- |
| Which household model fits the question? | `python -m qfe_infra.capabilities search HANK` | [Inspect each match](capabilities.md) for its asset choices, period, runtime and independent checks. |
| When should the study stop? | `python examples/study_design.py` | Compare [a descriptive study, a blocked extension and abstention](research_design.md). |
| Which quantities can move between models? | `python examples/economic_links.py` | Test [compounding, cash flows and expected returns](relationships.md) at a common cutoff. |
| Which shock raises the nominal yield by 25 bp? | `python examples/policy_experiment.py` (`econometrics`) | Compare [target and achieved rates](policy_experiment.md), then change the household grouping. |
| What travels with a calibration? | `python examples/calibration_transfer.py` (`econometrics`) | Change the [pension rule and balance targets](calibration_transfer.md), re-establish equilibrium and reverse the substitution order. |
| Can a second calculation catch the wrong result? | `python -m examples.verification --flagship` (`econometrics`) | Trace [shared inputs and independent calculations](verification.md). Save the actual [specification and results](claims.md). |
| When does income become available to spend? | `python examples/settlement.py` | [Reconcile payments and currency translation](settlement.md). Check the [order decision clock](decision_audit.md) separately. |
| Can an interrupted study reuse a receipt? | `root=$(mktemp -d) && python examples/study_recovery.py "$root" --steps 1` (`tools`, Linux) | [Resume by mission ID](recovery.md#run-a-two-step-example) in the same directory. |

For a closer reading of the algorithms, [ten worked examples](teaching.md)
pair an invariant with code, a counterexample and an extension exercise.

## Model estimation and transfer

| Question | Start here |
| --- | --- |
| Which parameters can the observations identify? | [Estimators and diagnostics](professional_inference.md) and [calibration inputs](calibration_inputs.md) |
| Which US data and assumptions enter a model? | [Rebuild seven references](us_editions.md) and [interpret unmatched moments](heterogeneous_us.md) |
| What changes when a project replaces a reference? | [Run independent checks and refit a model](replication.md) |
| What can an agent select, fit and defend? | [Model discovery, controlled research and scientific review](model_missions.md) |

## Integrated research

The [flagship project](../examples/monetary_policy_to_execution/README.md)
runs in the 0.3.0 source tree or in its own directory with the matching
wheel installed. Only the final row below requires the tools extra.
The other commands use base Python dependencies.

| Question | Command | Guide |
| --- | --- | --- |
| Which solved models and calibrations can I use? | `python -m examples.reference_models catalog` | [Snapshots, fits and filters](reference_models.md) |
| How do costs and demand affect investment and prices? | `python -m examples.transmission` | [Choice, production and claims](transmission.md) |
| How do I prepare a new synthetic archive? | `python -m examples.monetary_policy_to_execution.generate outputs/releases` | [Release clock](integration.md) |
| Can I reproduce the account? | `python -m examples.monetary_policy_to_execution.run outputs/releases/public.jsonl outputs/stocks` | [Study and independent verification](../README.md#from-monetary-policy-to-market-execution) |
| Which assumptions change the result? | `python -m examples.monetary_policy_to_execution.experiments outputs/releases/public.jsonl` | [Matched comparisons](research_evidence.md#monetary-policy-and-market-execution) |
| How does the decision horizon affect welfare? | `python -m examples.investment_system` | [Finite control and execution](integrated_investment.md) |
| Can an independent analyst challenge the evidence? | `python -m examples.integrated_mission` | [Permissions and matched evaluations](integrated_agents.md) |

For the stock account, run `python -I -S examples/monetary_policy_to_execution/verify.py outputs/stocks/study.json`.
Add `.[econometrics]` for paired intervals, `.[ml]` for trees, `.[mcp]` for
the read-only research server or `.[qah]` for local GGUF inference.
Solving a fresh structural model uses the [Julia environment](economics.md#ce1).

## Issuer research

The [corporate finance guide](corporate_finance.md) covers the 0.3.0
source tree. Use the base installation for synthetic accounts, valuation
and financial policy. Add `.[econometrics,ml]` for forecasts, the
[Julia environment](economics.md#ce1) for structural studies and `.[tools]`
for scripted agent evaluation. Local inference uses `.[qah]`.

| Question | Command | Guide |
| --- | --- | --- |
| Which statements changed after a restatement? | `python -m examples.issuer_accounts` | [Journal and SEC archives](issuer_accounts.md) |
| What did an analyst know at a forecast origin? | `python -m examples.issuer_forecast` | [Cash flows](issuer_forecast.md) |
| When do operating and equity values agree after adjusting for debt? | `python examples/corporate_valuation.py` | [Claim valuation](corporate_valuation.md) |
| Who receives a tax benefit or pays an issuance fee? | `python examples/corporate_policy.py` | [Financial policy](corporate_valuation.md#auditing-transfers) |
| How much of a cost shock passes into prices? | `python examples/product_market.py` | [Industrial organization](product_market.md) |
| How does default change the proceeds of a new loan? | `python examples/dynamic_firm.py` | [Dynamic firms](dynamic_firm.md) |
| Can a stock and bond replicate a claim on production? | `python examples/production_pricing.py` | [Production pricing](production_pricing.md) |
| Can an agent defend a valuation as of a cutoff? | `python -m examples.issuer_mission` | [Fundamental research](issuer_mission.md) |

## Data and factor research

Use `.[research,ml]` for the group. The historical universe command describes user-supplied inputs.

| Question | Command | Guide |
| --- | --- | --- |
| Which stocks were eligible at each close? | `python examples/research_panel.py` | [Universe](universe.md) |
| Did future data change a historical signal? | `python examples/research_factors.py` | [Factors and audits](factors.md) |
| How do 30 market factors and 11 financial factors compare? | `python examples/evaluate_factors.py --demo-statements` | [Evaluation](research.md) · [Filings](fundamentals.md) |
| Can I reproduce every factor trial, including failures? | `python -m qfe_infra.experiments --help` | [Experiment registry](experiments.md) |
| Does a bounded search improve on a fixed factor? | `python examples/discover_factors.py` | [Rolling selection and frozen holdout](experiments.md#phase-13g--冻结留出与账本核对) |
| How often does picking a Sharpe winner flag pure noise? | `python examples/search_reliability.py` | [Search reliability and sealed inputs](reliability.md) |
| Can I reconstruct historical membership and audit missing rows? | `python examples/historical_universe.py --help` | [Dated security histories](historical_universe.md) |

## Estimation and asset pricing

Use `.[research,ml,econometrics,pricing]`. The joint study also uses Julia for policy comparisons. For a smaller start, the European pricing benchmark needs only `.[pricing]`.

| Question | Command | Guide |
| --- | --- | --- |
| How uncertain are the panel estimates and validation loss differences? | `python examples/econometric_study.py --series-symbol DEMO00` | [Econometrics](econometrics.md) |
| How well do estimated risk prices explain returns on held-out assets and dates? | `python examples/asset_pricing.py` | [Empirical asset pricing](asset_pricing.md) |
| Do size and value reduce pricing errors on unseen industry portfolios? | `python examples/empirical_pricing.py` | [Monthly replication and paired tests](empirical_pricing.md) |
| How do P forecasts, Q marks and investor outcomes compare? | `python examples/joint_research.py` | [Premia, hedge accounts and frozen policies](joint.md) |
| How do European option prices converge to Black–Scholes? | `python examples/european_pricing.py` | [P/Q diagnostics and pricing errors](derivatives.md#reproduce-the-benchmark) |
| Can dated option quotes reprice held-out strikes? | `python examples/option_surface.py` | [Synthetic surface and Greeks](derivatives.md#dated-european-surface) |
| How do forward and futures cash flows differ? | `python -m examples.forward_carry` | [Forward and futures payments](derivatives.md#curves-and-forwards) |
| How does assignment affect a covered call? | `python examples/option_account.py` | [Option ledger](derivatives.md#european-lifecycle) |

## Economic models and policy

Set up [Julia and its package depot](economics.md#ce1) for the structural examples. Install `.[econometrics,research]` for the Python analyses. The nowcast example runs without Julia.

| Question | Command | Guide |
| --- | --- | --- |
| What changed at each GDP nowcast update? | `python examples/nowcast.py` | [Vintage replay and forecast errors](economics.md) |
| How do VFI and EGM compare at market clearing? | `python examples/households.py` | [Household benchmark](economics.md#ce2) |
| Do continuous household policies conserve probability? | `python examples/continuous.py` | [HJB and KFE](economics.md#ce3) |
| How accurate are linear macro responses? | `python examples/dsge.py` | [RBC and New Keynesian paths](economics.md#ce4) |
| How does policy affect heterogeneous households? | `python examples/hank.py` | [Life-cycle HANK](economics.md#ce5) |
| Who bears a policy rate change? | `python examples/macro_finance.py` | [Household exposures and policy transmission](macro_finance.md) · [SCF checks](survey_exposure.md) |
| Can noisy trade signs identify informed arrivals? | `python examples/structural_inference.py` | [Recovery, interval coverage and prior sensitivity](structural_inference.md) |
| Do frozen structural forecasts improve decisions on the same release calendar? | `python examples/empirical_validation.py` | [Paired GDP validation](empirical_validation.md) |
| Can a structural model forecast GDP first releases? | `python examples/structural_estimation.py` | [Synthetic recovery and offline GDP replay](economics.md#ce6) |
| How do equilibrium and empirical pricing kernels compare? | `python examples/equilibrium.py` | [Lucas trees and held-out Euler errors](equilibrium.md) |
| How much does aggregate trading speed change liquidation policy? | `python examples/crowding.py` | [Mean field game](crowding.md) |
| How does a limit on annual equity financing affect investment and firm value? | `python examples/investment.py` | [Corporate investment](investment.md) |
| How do portfolio flows move prices when holdings identify demand? | `python examples/asset_demand.py` | [Elasticities and market clearing](asset_demand.md) |
| How much spread covers informed trading? | `python examples/liquidity.py` | [Quotes and auctions](liquidity.md) · [TAQ diagnostics](taq_spreads.md) |

## Learning and stochastic control

Use `.[advanced]` for the neural and reinforcement learning studies. For CPU-only Linux, install the [CPU build of PyTorch](https://pytorch.org/get-started/locally/) first with `python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'`.

| Question | Command | Guide |
| --- | --- | --- |
| Which labels had matured by a training cutoff? | `python examples/build_ml_dataset.py` | [Datasets and forecasts](ml.md) |
| Do L1 inputs help boosting or GRU forecasts? | `python examples/advanced_models.py` | [Matched forecasts and neural SDF](advanced_models.md) |
| Can RL recover known optima and value a logged policy? | `python examples/learning_basics.py` | [Control, gradients and offline RL](learning_basics.md) |
| How close are learned policies to pricing and welfare benchmarks? | `python examples/learning_control.py` | [Martingale tests, hedges and welfare](learning_control.md) |
| Is unilateral deviation profitable against a changing opponent? | `python examples/learning_competition.py` | [Multi-agent markets](learning_competition.md) |
| How do route choice and quoting respond to latency and queues? | `python examples/learning_execution.py` | [Execution and market making](learning_execution.md) |
| Does a learned expression generator survive full-search noise tests? | `python examples/learning_factors.py` | [Adaptive search](learning_factors.md) |
| How close are HJB policies to the Merton solution? | `python examples/portfolio_control.py` | [Investor control](control.md) |
| How do costs, income and later opens change an investor policy? | `python examples/policy_replay.py` | [Portfolio policy replay](control.md#17h) |

## Allocation and strategy operations

Use `.[research,ml,risk]`. See the [six-account study](../README.md#six-account-study) for a matched comparison with sector and volatility limits.

| Question | Command | Guide |
| --- | --- | --- |
| What did rebalancing cost? | `python examples/compare_portfolios.py` | [Allocation](allocation.md) · [Comparison](comparison.md) |
| How did positions contribute to volatility? | `python examples/compare_models.py --risk` | [Risk and optimization](risk.md) |
| When do size or stock loans constrain the same trades? | `python examples/capacity.py` | [Costs and capacity](capacity.md) |
| How do risk budgets and alarms respond to shared shocks? | `python examples/strategy_operation.py` | [Multi-strategy operation](strategy_operation.md) |
| Do strategy books reconcile after shared trades and costs? | `python examples/strategy_books.py` | [Capital allocation](strategy_books.md) |

## Execution and market simulation

Use `.[research,risk]` for these studies. The tick benchmark has a Python path and an [optional C++20 build](ticks.md).

| Question | Command | Guide |
| --- | --- | --- |
| How much time goes to bar publication and Python strategies? | `python -m examples.benchmark_bars --profile` | [Callback replay](native_replay.md#n1) |
| How do fixed trade schedules compare across accounts? | `python -m examples.benchmark_replay --library build/n/libqfe_replay.so` | [Build both kernels](native_replay.md#n2) · [Batch comparison](native_replay.md#n5) |
| Which outcomes require an order book? | `python -m pytest -q tests/test_replay_clocks.py` | [Simulation clocks](replay_clocks.md) |
| How fast is receive-ordered tick sequence validation? | `python examples/tick_benchmark.py` | [Python and optional C++20](ticks.md) |
| How do books and order flow recover after a sequence gap? | `python examples/book_replay.py` | [Trades and L1–L3 replay](book_replay.md) |
| What changes when traders react to liquidity? | `python examples/interactive_markets.py` | [Interactive books and finite populations](interactive.md) |
| Can a partial fill beat a cancellation? | `python examples/venue.py` | [Exchange and trader clocks](venue.md) |
| How do rolls and corrections affect cash? | `python -m examples.futures_account` | [Futures ledger](backtesting.md#futures-account) |
| How do debit interest, stock borrow and forced exits interact? | `python -m examples.margin_account` | [Equity margin](backtesting.md#equity-margin-account) |
| How are partial fills charged and cancelled? | `python -m examples.order_replay` | [Order revisions](backtesting.md#order-changes-and-partial-fills) |
| What exposure remains after a failed leg? | `python -m examples.paired_orders` | [Paired and linked orders](backtesting.md#paired-and-linked-orders) |
| How do settlement revisions affect long and short futures positions? | `python examples/futures_inputs.py` | [Synthetic USD variation margin](backtesting.md#variation-margin-check) |

## LLM agents and research

With an installed wheel, [inspect a read-only client workspace or run a scripted mission](llm_agents.md#在自己的项目中试用)
outside the repository. Both checks work without model calls. The [client record](llm_agents.md#外部客户端)
separates SDK checks from native tool discovery and execution.

For the checkout examples below, use `.[tools,mcp,research,ml,risk]`. Check
[isolation requirements](isolated.md) before enabling generated code with `--execute` or `--run`.

| Question | Command | Guide |
| --- | --- | --- |
| Can a tool resume the same six trials and deny holdout access? | `python examples/lab_tools.py` | [Offline benchmark](llm_agents.md#首个验收任务) |
| Can the QFE Agent Harness run a mission independently? | `python examples/agent_mission.py` | [Script and model verification](llm_agents.md#llm3) |
| Does an independent reviewer catch unsupported research claims? | `python examples/review_missions.py` | [Paired review](llm_agents.md#llm9) |
| Can a later mission cite an earlier result without seeing future corrections? | `python examples/evidence_memory.py` | [Dated evidence and counterevidence](evidence_memory.md) |
| Can two papers lead to a falsifiable study before seeing outcomes? | `python examples/literature.py` | [Evidence and preregistration](literature.md) |
| Can a generated factor be checked and repaired under isolation? | `python examples/research_code.py --execute` | [Limited arithmetic and repair](research_code.md) |
| Which proposals survive refutation and a fresh sample? | `python examples/agent_discovery.py --run` | [Paired factor discovery](agent_discovery.md) |
| Does independent review improve decisions at equal model cost? | `python examples/research_teams.py --run` | [Single worker and team](research_teams.md) |
| Can a release wake a mission exactly once after reconnect? | `python examples/event_missions.py` | [Event replay](llm_agents.md#llm8) |
| Do the three client configurations match the CLI? | `python -m examples.lab_clients` | [Adapter and client checks](llm_agents.md#外部客户端) |
| Can an agent defend a preregistered conclusion? | `python examples/autonomous_research.py` and `python -m examples.evaluate_agents` | [Research evaluation](llm_agents.md#llm7) |
| Can a model request a portfolio allocation without bypassing risk? | `python examples/portfolio_missions.py` | [Simulation intents](llm_agents.md#llm10) |

## Account checks and paper trading

Use `.[tools,research,risk]`. The paper flags authorize local simulations. Review [account permissions](paper_accounts.md) before running a drill. The allocation benchmark runs a deterministic rule by default. For model comparisons add `--model PATH` with a trusted GGUF file and install `.[qah]`.

| Question | Command | Guide |
| --- | --- | --- |
| Do buy limits hold after earlier fills at the same open? | `python -m examples.open_limits` | [Decimal cross-check](backtesting.md#opening-position-limits) |
| Can I compare historical balances across all three engines? | `python examples/account_integrity.py --help` | [Three-way replay](account_integrity.md) |
| How do I replace a task without closing its account? | `python -m qfe_infra.paper.manage --help` | [Persistent accounts](paper_accounts.md) |
| Will an autonomous worker repeat an order after reconnecting? | `python examples/paper_missions.py --paper-account drill` | [Paper mission comparison](llm_agents.md#llm11) |
| Do allocation proposals survive recovery and independent checks? | `python examples/allocation_benchmark.py --paper-account drill` | [Matched model and harness tests](llm_agents.md#llm12) |
| Can an agent follow a mandate across changing drawdowns and outages? | `python examples/paper_management.py --paper-account drill --authorize-paper-agent` | [Annual paper evaluation](paper_management.md) |
| Can a supervisor recover without reviving old permissions? | `python examples/paper_supervision.py` | [Paper drills and monitoring](paper_supervision.md) |
| Can a worker recover after losing a broker reply? | `python -m qfe_infra.paper --help` | [Local paper operations](paper.md) |

## Scope of the examples

- **Information timing.** Quarterly statements enter the panel on the first UTC
  session strictly after both publication and provider availability. Corrections
  change subsequent decisions only.
- **Prediction timing.** A signal at close *t* uses features available at that close.
  A label for horizon *h* runs from open *t+1* to open *t+1+h*. Training requires
  mature labels. Prediction candidates do not depend on future tradability.
- **Execution.** The default replay supports long-only USD cash accounts, whole shares,
  market orders and full fills at a later open. Gaps can cause rejection. Missing
  bars can preserve a valuation but cannot produce fills.
- **Scope.** A three-stock example includes selected historical membership changes.
  Broader histories, delisting proceeds and consensus estimates require user inputs.
  The project does not supply a survivorship-free universe.
  The `hft` CSV adapter reads bars. [Book simulation](interactive.md) and
  [control and learning](architecture.md#stochastic-control-and-reinforcement-learning)
  are separate studies. The paper broker has no live route.

See the [historical pilot](history_pilot.md), [SCF and 13F](public_surveys.md) and [NYSE trades and NBBO](taq_sample.md) for local data coverage and exclusions.
