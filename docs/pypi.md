# QFE Infra

**Quantitative Finance & Economics Infrastructure** provides economic models,
statistical tools and an event-driven trading simulator. Use the Python API
or command line in your own project. You control the data, computing
resources, model estimates and accounts.

## Run a first simulation

Use Python 3.11 or later in a fresh virtual environment.

```bash
python -m pip install qfe-infra
qfe demo
```

The demo runs offline on ten synthetic bars. A purchase of 100 shares at
USD 103, a USD 1.30 commission and a final price of USD 111 leave
USD 100,798.70 in equity. The base installation needs no database, API
credentials, native compiler or language model.

## Choose a method before running a study

Which household model can explain how a rate change affects spending?
Compare the available mechanisms, time units and runtime requirements
offline with the base package.

```bash
qfe capabilities search HANK
qfe capabilities inspect distributional_hank
qfe capabilities evidence rate_target
```

The [method guide](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/capabilities.md)
returns public Python entry points, assumptions and examples. Search
covers a selection of the library. Inspect the example before running it.
The [quarterly policy study](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/policy_experiment.md)
uses the econometrics extra to solve for a quoted rate change and compare
initial household cohorts with changing wealth ranks.

## From Monetary Policy to Market Execution

Which companies lose orders when borrowing costs rise? Would a better
model of their customers lead to a better investment decision?
The [flagship study](https://github.com/Weittgenstein/qfe-infra/tree/main/examples/monetary_policy_to_execution)
follows three fictional homebuilders from a rate announcement to the
next day's trades. Use only records available at each close, compare
cash flow forecasts and independently reconstruct the investor's account.
The stock portfolio runs offline with the base package.

## From a policy change to a portfolio

How does a rate increase affect household spending? Can information
available before the announcement improve an investor's decision after
trading costs? The [standalone experiment](https://github.com/Weittgenstein/qfe-infra/tree/main/examples/policy_to_portfolio)
connects household responses to equity prices, a learned forecast and
simulated trades. It states the additional pricing assumptions, uses
synthetic inputs and independently checks six account ledgers.

## Build your own project

- [Install optional dependencies](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/getting_started.md)
  and [write a strategy](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/extensions.md)
  using the `qfe_infra` namespace.
- [Explore the models](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/models.md)
  and [review the evidence](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/research_evidence.md)
  for pricing, forecasting, risk and policy experiments.
- [Rebuild dated US references](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/us_editions.md)
  from local archives. Supply your own data, check the calibration and
  [transfer a model](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/replication.md)
  to a separate research project.
- [Use agent tools](https://github.com/Weittgenstein/qfe-infra/blob/main/docs/llm_agents.md)
  with separate permissions for research, holdout evaluation and paper orders.

The links above follow the development branch. For examples, documentation,
tests and optional C++20 sources matching an installed version, use its
[release source archive](https://github.com/Weittgenstein/qfe-infra/releases).
