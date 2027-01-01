# QFE Infra

**Quantitative Finance & Economics Infrastructure** is an open-source,
self-hosted toolkit for researchers and AI agents. QFE Infra brings
economic theory, empirical research and financial decision-making into
a shared computational framework. Study individual mechanisms or connect
models across disciplines while keeping each model's assumptions,
information set and accounting identities explicit.

Our flagship example, [From Monetary Policy to Market Execution](#from-monetary-policy-to-market-execution),
shows how these models work together in a single study, from a policy
announcement to the trades an investor can execute.

[Source and examples](https://github.com/Weittgenstein/qfe-infra) · [Installation guide](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/getting_started.md)

| Goal | Start here |
| --- | --- |
| Try the CLI | [Quickstart](#quickstart) with Python 3.11+ and offline demo data |
| Choose a method | [Model index](docs/models.md) · [`qfe capabilities`](docs/capabilities.md) · [Ten worked examples and counterexamples](docs/teaching.md) |
| Build your own research or trading project | [Python API](#python-api) · [Standalone example](examples/policy_to_portfolio/README.md) · [Agent access](#using-ai-agents) |
| Reproduce a result | [Flagship study](#from-monetary-policy-to-market-execution) · [Research examples](#research-examples) · [Evidence and limitations](docs/research_evidence.md) |
| Propose or review a change | [Contributing](#contributing) · [Plan a contribution](CONTRIBUTING.md#plan-a-larger-contribution) · [Start with an AI assistant](CONTRIBUTING.md#first-session-with-an-ai-assistant) |

## Research questions

| Field | What you can investigate |
| --- | --- |
| Microeconomics and macroeconomics | How do [households](docs/macro_finance.md) and [firms](docs/investment.md) respond to policy and financing constraints? |
| Econometrics and statistical learning | Do [structural forecasts](docs/empirical_validation.md), [factor models](docs/factors.md) or [neural networks](docs/advanced_models.md) work with information available at the time? |
| Asset pricing and financial mathematics | Can [equilibrium](docs/equilibrium.md) or [empirical](docs/empirical_pricing.md) models price an unseen claim? How do [option hedges](docs/joint.md) behave under stress? |
| Decisions and risk | How do costs, income risk and constraints change [optimal decisions](docs/control.md) and [portfolio risk](docs/risk.md)? |
| Markets and execution | How does [crowding](docs/crowding.md) change prices? Which orders [fill](docs/book_replay.md), and can we [reconcile the account](docs/account_integrity.md)? |
| AI agents | Can an agent [recover a research task](docs/llm_agents.md#llm5), [challenge a claim](docs/llm_agents.md#llm9) or operate within a [paper mandate](docs/paper_management.md)? |

The [corporate finance studies](docs/corporate_finance.md) in the source
checkout follow an issuer from [dated financial statements](docs/issuer_accounts.md)
through [cash flow forecasts](docs/issuer_forecast.md) to [valuation and financing](docs/corporate_valuation.md).
Explore how [competition](docs/product_market.md) affects margins and when
[household state prices](docs/production_pricing.md) agree with a constant
discount rate.

## Quickstart

Use Python 3.11+ and Bash in a new project directory. The base installation
provides the CLI, Python API, NumPy and pandas. The demo runs offline
on a CPU without Git, credentials, a database, Julia or an LLM.

Get the library from [PyPI](https://pypi.org/project/qfe-infra/) and
the examples from the matching source distribution. [Version 0.4.0](CHANGELOG.md#040)
adds method discovery, policy experiments and research checks. For an
unreleased revision, [install the checkout](docs/getting_started.md#install-from-a-checkout)
and record the Git commit with your results.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install qfe-infra
python -m pip check
qfe demo --output-dir outputs
```

Expect **`final_equity` of 100798.70** and one fill in the new run directory.
The [ten-bar example](examples/data/DEMO.csv) starts with USD 100,000 in cash.
The strategy buys 100 shares at the second open of 103 and pays USD 1.30 in
commission. The last close of 111 gives a gain of USD 798.70 after costs.

For a repeatable installation, [pin the release](docs/getting_started.md#install-from-pypi)
or [install a checked wheel](docs/getting_started.md#install-a-wheel-in-a-separate-project).
See the [release notes](CHANGELOG.md) for version history.

## Build your own project

Install QFE Infra as a dependency. Keep the research question, private data,
estimates, strategy and account records in your own repository. The
[model index](docs/models.md) identifies reference calibrations and what to
recompute as new data arrive. Use a checkout when you need the example
scripts, tests or optional native build.

### Python API

Run the same replay in your project using the installed demo bars.

```python
from importlib.resources import as_file, files

from qfe_infra import Backtest, BacktestConfig

with as_file(files("qfe_infra").joinpath("DEMO.csv")) as bars:
    config = BacktestConfig(csv_dir=bars.parent, symbol_list=("DEMO",))
    result = Backtest(config).simulate_trading()

print(result.fills[["timeindex", "symbol", "quantity", "fill_price"]])
print(result.metrics["final_equity"])
```

Next, [write a strategy](docs/extensions.md) or [use your own data](docs/configuration.md#use-your-own-data).
Keep private inputs and fitted models in your own project. The
[migration guide](docs/publishing.md#project-identity) covers earlier imports,
saved objects and client workspaces.

[Rebuild a US reference](docs/us_editions.md) or
[refit a model outside the checkout](docs/replication.md). The latter
example changes the GDP release calendar and sample, checks the restored
posterior and asks how a growth scenario affects a household's ability
to fund a liability.

## Research examples

Each example starts with a research question. Explore a single economic
mechanism, compare competing models or follow an investment decision
from its economic foundations through execution.

### From Monetary Policy to Market Execution

> **Flagship example**
>
> This study offers the most comprehensive demonstration of how QFE Infra
> connects economics and finance. Follow a monetary policy shock through
> mortgage rates and household purchasing decisions. Trace how three
> competing homebuilders turn orders into cash flows and ask what their
> share prices imply about future profitability.
>
> Test whether these insights improve machine learning forecasts of stock
> returns. Build a portfolio and compare selling shares with buying
> protective puts. Follow orders across two simulated venues, then
> independently reconstruct cash and positions from fills before the
> next decision.

**Can a better understanding of customers improve an investment decision?**
Start with 36 synthetic quarters of filings, lending rates, surveys and
market data. The analyst revises each cash flow forecast after a policy
announcement. The investor sees only information received by the close.
Orders compete for liquidity at two venues on the next trading day.

| Research question | What to inspect |
| --- | --- |
| Which firms lose orders when mortgage payments rise? | [Household budgets and product choice](docs/transmission.md) determine who can buy and which alternatives remain. |
| How much of a new order reaches shareholders? | [Deliveries, inventory and debt service](docs/integration.md#operating-forecasts) change the timing of revenue and cash. |
| What does the market price imply? | [Reverse DCF](docs/integration.md#market-expectations-and-physical-forecasts) gives a range of conditional margins. Forecast returns separately on completed holding periods. |
| Should the investor sell shares or buy puts? | Compare [risk, premiums and basis exposure](docs/integrated_investment.md) on the same scenarios, then settle the hedge. |
| How much of the target can be filled? | Reconstruct [executions and custody](examples/monetary_policy_to_execution/verify.py) before using the account for another decision. |
| Can an AI agent challenge the valuation? | Give a [second analyst](docs/integrated_agents.md) the dated evidence. Grant paper trading and outcome scoring separately. |

Run from the root of the **0.4.0 source tree** in an active environment.
The default study runs offline with the base dependencies.

```bash
python -m pip install .
work=$(mktemp -d)
python -m examples.monetary_policy_to_execution.generate "$work/data"
python -m examples.monetary_policy_to_execution.run "$work/data/public.jsonl" "$work/stocks"
python -I -S examples/monetary_policy_to_execution/verify.py "$work/stocks/study.json"
```

The reference account starts with USD 100,000. The verifier reconstructs
347 fills, USD 191.51 in commissions and USD 144,521.62 in ending wealth.
The analyst abstains on 11 of 35 dates. In a matched experiment the
product model increases cash flow forecast error but improves the investor's
certainty equivalent on this path. Both effects depend on the simulated
economy and the analyst's assumptions.

[Run the eleven comparisons](docs/research_evidence.md#monetary-policy-and-market-execution)
or [move the project outside the repository](examples/monetary_policy_to_execution/README.md).
Remove the generator, replace the data provider and reproduce the ledger.
Then change the business from home deliveries to subscription renewals.

Why did changes in three order forecasts leave the account unchanged?
The [delivery experiment](docs/flagship_attribution.md) traces the
effect of rounding and capacity through to cash flows and positions.

<a id="from-policy-news-to-a-portfolio"></a>

### Trading on policy expectations

**Who pays when interest rates rise?** In a two-asset heterogeneous-household
model, a change in floating payments redistributes income even when total
transfers are zero. Households differ in how much of a receipt they spend.
Compare consumption and equity prices under three exposure patterns.

**What could an investor do before the announcement?** The
[standalone project](examples/policy_to_portfolio/README.md) turns those
impact responses into a synthetic index under explicit pricing assumptions.
A logistic model uses a noisy survey. A second investor uses historical
frequencies. Freeze both after 240 observations and compare 120 new events.
Trace each forecast through a cost-aware portfolio choice to a next-open
fill and the subsequent account balance.

Run from the root of a source checkout in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[econometrics,ml]"
cd examples/policy_to_portfolio
report=$(python -I run.py)
python -I -S verify.py "$report"
```

Change the cost from 2 to 10 basis points. The forecasts stay the same,
but the optimal orders change. On the default reset path the survey account
makes 52 fills at 2 bp and 38 at 10 bp. A separate
[verifier](examples/policy_to_portfolio/verify.py) reconstructs the pricing
and accounts with the Python standard library. It prints a Markdown report
after every ledger passes. The example uses reference
responses by default. [Recompute them with Julia](examples/policy_to_portfolio/README.md#recompute-the-economic-inputs)
or [check the results across seeds](docs/research_evidence.md#policy-news-and-trading-costs).
The simulated survey contains information by design. No historical
investment performance is implied.

<a id="research-workflow"></a>

### Does better asset pricing improve investor welfare?

In a [macro-finance experiment](docs/joint.md#18c--结构情景与同一投资者), an
equilibrium model priced a held-out asset more accurately than an empirical
model under two calibrations. After trading costs, the empirical rule delivered
higher investor welfare with synthetic inputs. The structural rule did better
when calibrated using historical GDP releases. Both markets and accounts were
simulated. [Recompute the pricing, forecast and welfare scores](docs/research_evidence.md#recompute-the-three-scores)
from the exported decisions and payoffs.

### How do households respond to monetary policy?

Which policy shock raises the quoted rate by 25 basis points?
[Solve for a specified rate change](docs/policy_experiment.md)
and compare spending by initial wealth with spending by current rank.

Compare
[household consumption under different rate exposures](docs/macro_finance.md)
or [score GDP forecasts against first releases](docs/empirical_validation.md).
For a market design question, examine [private information and liquidity](docs/liquidity.md)
or test deviations in a [mean field trading game](docs/crowding.md).

Browse [commands by research question](docs/workflows.md). Reproduction
requires the matching revision, assumptions and data vintage. Historical
[coverage and exclusions](docs/history_pilot.md) vary across studies.

<a id="six-account-study"></a>

### From stock selection to portfolio risk

How much of a result comes from the forecast and how much from the allocation
rule? Run six accounts over the same dates with the same trading costs.
The study uses scripts in `examples/`. Start in a fresh shell and record the
commit printed by Git alongside your results.

```bash
git clone https://github.com/Weittgenstein/qfe-infra.git
cd qfe-infra
git rev-parse HEAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[research,ml,risk]"
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/compare_models.py --demo-statements --risk \
    --max-sector .35 --max-volatility .20 --output-dir outputs/risk
```

The example generates 30 stocks over 600 weekdays with synthetic sector labels
and quarterly revisions. It selects a model on validation data, refits every
20 sessions and produces forecasts for 118 out-of-sample sessions.
Record the numerical libraries and thread counts alongside the results.
Small changes in optimized weights can [change individual trades](docs/validation.md#six-account-reproducibility).

Compare forecast Top-K, fixed-factor Top-K and eligible equal weight with
minimum variance, risk parity and mean–variance. The three optimized accounts
use trailing covariance and the requested sector and volatility limits.
Open the printed HTML report, then inspect `summary.csv`, `realized.csv` and
the [account ledgers](docs/risk.md) to see where results diverge.
These six accounts cover selected combinations. Isolating the effect of
a new forecast requires holding the allocation rule and constraints fixed.

### Hedging under trading frictions

When does an option help more than a smaller position? Run the
[finite investment study](docs/integrated_investment.md) to compare seven
policies over 64 paths. Trace a put through purchase and expiry, then
let the stock and its hedge move in different directions.

### From portfolio targets to executed orders

Keep the parent orders fixed and change the execution schedule. Then let
[partial fills affect the next target](docs/integrated_investment.md#phase-41--what-does-liquidity-change).
For a separate question about historical data, [replay a recorded book](docs/book_replay.md)
and examine which quotes were visible when the order was sent.

## Using AI agents

With 0.4.0 or later, try `qfe capabilities search HANK`.
Inspect the candidates' [assumptions and checks](docs/capabilities.md)
before [choosing a research design](docs/research_design.md).

- **Bring a client.** Use Codex or Antigravity CLI (`agy`) with the permissions
  you grant. [Generated workspaces](docs/llm_agents.md#外部客户端) include a
  shared skill and expose a synthetic experiment through the CLI and MCP.
  This checkout uses [`qfe-lab` and `qfe_lab`](docs/llm_agents.md#client-identifiers).
  Both profiles passed the MCP SDK checks. Codex App Server ran the tools
  without model inference. [Antigravity CLI](docs/validation.md#antigravity-cli)
  used a model to read one experiment through `lab_show` with the MCP
  server supplied explicitly at session start.
- **Run a local mission.** The [QFE Agent Harness](docs/llm_agents.md#在自己的项目中试用)
  handles task state, budgets, permissions, recovery and evidence. Start with
  a script or supply a compatible local GGUF model. The current worker has
  no built-in hosted model API or paid usage accounting.

An external client can also [inspect a single mission](docs/llm_agents.md#断开和重连).
Restrict file, shell and network access separately. No LLM is required for
the economic models, backtests or the standalone study.

## Research assumptions

In the daily trading examples, features use information available at the close. Training requires mature
labels. The default daily replay trades whole shares in a long-only USD cash
account at a later open. Gaps can cause rejection. A missing bar can preserve
a valuation but cannot produce a fill. For repeated simulations, compare
[independent cash accounts](docs/native_replay.md#n5) on the same bars
using Python or an optional C++20 backend for fixed orders. See the [timing and execution rules](docs/backtesting.md#event-timing-and-execution)
and [how position limits apply across fills](docs/backtesting.md#account-and-cost-assumptions).

## Documentation

QFE Infra is self-hosted. You control the data, credentials, compute, private
models and account records. Research, holdout access and paper orders require
separate permissions. All orders stay in simulation.

- [Installation and first run](docs/getting_started.md) · [Resource requirements](docs/configuration.md) · [Extension guide](docs/extensions.md)
- [Architecture and project boundaries](docs/architecture.md) · [Roadmap](docs/roadmap.md) · [Validation record](docs/validation.md)
- [Data storage](docs/datasets.md) · [External providers](docs/real_data.md) · [Paper operations](docs/paper.md)

## License and citation

QFE Infra is licensed under [Apache-2.0](LICENSE). You can use it in
teaching, academic research and commercial projects. Supply your own data
and model weights under their respective terms. See the [attributions](NOTICE.md)
and [source inventory](docs/publishing.md#scope-and-provenance) for the
origins of the replay interfaces and the scope of the examples.

If you use QFE Infra in a paper, please cite the software using
[CITATION.cff](CITATION.cff) and identify the version or commit, data
vintage and model calibration. Cite the original research and data sources
separately.

## Contributing

You can reproduce a result, challenge an assumption or develop a component.
See [governance](GOVERNANCE.md) and the [code of conduct](CODE_OF_CONDUCT.md).
For a code change, [clone your fork and create a topic branch](CONTRIBUTING.md#work-from-a-fork).
For a read-only review you can clone the
[upstream repository](https://github.com/Weittgenstein/qfe-infra) directly.
If you use an AI assistant, start with the [first-session prompt](CONTRIBUTING.md#first-session-with-an-ai-assistant).

From the checkout root, use Python 3.11+ and Bash. The interface tests
exercise both import names including the machine learning module.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml,test]"
python -m pip check
python -m pytest -q tests/test_qfe_infra.py tests/test_release.py tests/test_dco.py
```

These are initial checks. Follow the [contribution guide](CONTRIBUTING.md#develop-and-verify)
for focused tests, DCO sign-off and pull requests into `main`.
You can also [report a reproducible problem](CONTRIBUTING.md#report-a-problem).
Report vulnerabilities [privately](SECURITY.md).
