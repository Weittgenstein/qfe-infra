# S9 · Scientific library and implementation review

[S8 model audit](model_audit.md) · [Numerical comparisons](library_comparisons.md) · [Validation record](validation.md#s9-scientific-library-and-implementation-review) · [Reuse policy](architecture.md#library-reuse)

**Decision, December 21, 2026.** Keep the base installation unchanged.
Use QuantEcon, QuantLib, CVXPY and PyBLP as optional independent checks
on specific calculations. The first two candidates for broader use are
PyBLP for heterogeneous demand and QuantLib for dated cash flows. Each
needs a separate test against the corresponding economic specification.
Keep the existing homogeneous demand and analytic pricing calculations
as controls. The [comparison scripts](library_comparisons.md) reproduce
the evidence available for this decision.

The review covers the implementation at `be4ec63`. **Used** below means
the repository calls the library. **Compared** means an S9 numerical
experiment ran. All other candidates received a documentation and package
review only. The version numbers identify the artifacts or source snapshots
reviewed. License labels are upstream declarations. A distribution review
would also have to cover dependencies, bundled code, notices and data rights.

## Where an independent implementation helped

| S8 area and method | Comparison on synthetic inputs | Decision and next test |
| --- | --- | --- |
| [Discrete saving](audit/economics.md#discrete-household-saving--ce2) | [QuantEcon 0.13.1](https://pypi.org/project/quantecon/0.13.1/) policy iteration and the Python value iteration reference agreed on 800 choices. Maximum stationary probability difference was 1.11e−15 to three significant figures. | Keep this as a small-grid check. A narrow capital bracket contained a jump in excess supply. Require residuals and a separate ceiling sensitivity study on the general solver. |
| [European options](audit/pricing.md#brownian-paths-and-european-prices) | [QuantLib 1.44.1](https://pypi.org/project/QuantLib/1.44.1/) and the analytic implementation agreed within 2.85e−14 currency units per share on 144 prices. Both use the same model. | Keep the formula and test simulation coverage separately. Before using QuantLib for curves, match calendars, day count, compounding, interpolation and settlement on an irregular coupon schedule. |
| [Constrained allocation](audit/markets.md#covariance-and-constrained-portfolios) | [CVXPY 1.10.0](https://pypi.org/project/cvxpy/1.10.0/) with [Clarabel 0.11.1](https://pypi.org/project/clarabel/0.11.1/) and SciPy SLSQP both matched analytic weights within 1e−5 on four caps and rejected a fifth. | Keep SLSQP. Resolve the unused-category failure in constraint preparation. Test turnover with forced exits and volatility constraints against a separate convex program. This comparison excludes risk parity. |
| [Industrial organization](audit/issuers.md#pricing-power-and-entry) | The existing [PyBLP 1.3.0](https://pypi.org/project/pyblp/1.3.0/) check reproduced a logit coefficient, unit costs and normalized profits within 4.76e−14 on 64 markets. | Retain the optional check. For random coefficients, first recover the homogeneous limit. Vary integration nodes, starts and instruments, and check own and cross elasticities and diversion ratios. |

These comparisons test computations. They share some inputs, mathematical
assumptions and numerical dependencies. None measures deployment reliability,
causal identification or expected investment performance. In particular, two
wrappers around one solver would provide weak evidence of numerical accuracy.

The four Python packages in the table had releases in October or December
2026. Their release pages establish availability on the review date.
They give no guarantee of future maintenance. QuantEcon 0.13.1 needs
Python 3.12 and Numba. CVXPY 1.10.0 supports Python 3.11, but the solver
has its own binary and version requirements. For QuantLib, verify wheel
availability on each target platform. For PyBLP, record the installed
version alongside the formulation, optimization method and integration
rule. Recheck the API against that version when using the rolling manual.

## Current implementation choices

The [Python package](../pyproject.toml) supports Python 3.11 and above.
The following versions describe the local 3.12 environment. Reuse through
a documented public API is the default for standard operations.

| Used in this checkout | What to keep | What QFE Infra must still check |
| --- | --- | --- |
| NumPy 2.5.3, pandas 3.0.6 | Arrays, linear algebra and labeled data remain the only base dependencies. | Validate dates, joins, missing categories, index uniqueness and raw versus adjusted prices. Include empty levels and unobserved assets in [allocation tests](../tests/test_optimizer.py). |
| SciPy 1.18.1 | Keep [sparse stationary solves](../src/qfe_infra/economics/households.py), root finding and [constrained optimization](../src/qfe_infra/risk/optimizer.py). | Check the economics of the solution with independent residuals, bounds, feasibility and alternative brackets. A successful return code alone is insufficient. |
| statsmodels 0.14.6, linearmodels 7.1, arch 8.0.0 | Keep [Kalman filtering](../src/qfe_infra/economics/measurement.py), [IV2SLS](../src/qfe_infra/econometrics/causal.py), [panel estimators](../src/qfe_infra/econometrics/panel.py) and [conditional volatility](../src/qfe_infra/econometrics/volatility.py). | Preserve publication windows, rank and cluster checks. Compare against [Gaussian conditioning](../tests/test_measurement.py), [explicit dummy regressions](../tests/test_econometrics_panel.py) and a variance recursion. Validate the identification argument separately. |
| scikit-learn 1.10.0, joblib 1.6.0, PyTorch 2.15.0+cpu | Keep [pipelines](../src/qfe_infra/ml/models.py), [sequence models](../src/qfe_infra/ml/advanced_neural.py) and training infrastructure. | QFE Infra selects mature labels, freezes preprocessing at each origin and compares policies at matched costs. Retain [finite decision problems](audit/empirical.md#finite-horizons-and-bounded-actions) for exact evaluation. Record seed, threads and device. |
| Julia 1.13.0, JSON 1.12.2 and standard libraries | Preserve the [isolated process](../src/qfe_infra/economics/julia_bridge.py) and [project environment](../src/qfe_infra/economics/julia/Project.toml). | Keep independent Python checks for [equilibria](../src/qfe_infra/economics/reference.py), feasibility and distributions. Measure cold start, repeated solve and exchange costs separately. |
| PyArrow 26.0.1, exchange-calendars 4.13.4 and psycopg 3.3.5 | Preserve research tables, exchange sessions and transactional records behind [provider interfaces](migration.md#data-adapters). | Keep revision clocks, provenance, data quality and ledger invariants in QFE Infra. No storage migration or database benchmark was part of S9. |
| Pydantic 2.14.4, MCP SDK 2.3.0 and llama-cpp-python 0.3.38 | Keep [typed tools](../src/qfe_infra/lab/contract.py), [MCP transport](../src/qfe_infra/lab/mcp_server.py) and optional local inference. | The [QFE Agent Harness](../src/qfe_infra/qah.py) owns grants, evidence, budgets and recovery. Check model decisions, enforced denials and effects independently. No model inference was needed for the comparisons. |

The tested builds of NumPy, SciPy and scikit-learn require Python 3.12 or
newer. Keep dependency resolution and clean installation checks for 3.11
separate. [statsmodels 0.15.0](https://pypi.org/project/statsmodels/0.15.0/)
and [arch 9.0.0](https://pypi.org/project/arch/9.0.0/) fall outside the
declared ranges. Before relaxing either cap, replay dated fits, compare
likelihoods, covariance corrections and forecasts, and exercise archived
results under the old environment. No such upgrade was attempted.

## Candidate decisions

### Households, macroeconomics and equilibrium

Preserve the [reference levels](reference_models.md). An upstream example
may define a useful L1 replication. A US L2 calibration additionally needs a
dated sample, units, target moments, a reproducible fit, independent diagnostics
and explicit limits. The [SCF documentation](https://www.federalreserve.gov/econres/scf-documentation.htm)
and [current calibration](reference_models.md#an-empirical-income-profile)
provide a starting point for weighted cross-sectional comparisons. A project
owns its income process, country or industry overrides and investment rules.

| Candidate and upstream evidence | Recommended role | What would justify adoption |
| --- | --- | --- |
| [QuantEcon.py](https://github.com/QuantEcon/QuantEcon.py/blob/main/LICENSE) 0.13.1 (MIT, Python ≥3.12) and [QuantEcon.jl](https://github.com/QuantEcon/QuantEcon.jl) 0.18.0 (BSD-3-Clause, Julia 1.10 compatibility) | Use the [Python comparison](library_comparisons.md#household-policy-and-stationary-distribution) on small grids. Keep the [Julia example](https://julia.quantecon.org/multi_agent_models/aiyagari.html) as a replication source. | Match state ordering, transition probabilities, borrowing bounds and efficiency normalization. The dense transition tensor scales poorly with the number of assets. Compare sparse memory and runtime before using it for larger problems. |
| [HARK 0.17.2](https://pypi.org/project/econ-ark/0.17.2/) (Apache-2.0, Python ≥3.10) | Compare a matched [life-cycle problem](https://docs.econ-ark.org/examples/Gentle-Intro/Advanced-Intro.html) before generalizing the household block. | Match survival, timing of cash on hand, permanent-income normalization and the borrowing limit. Compare consumption, saving, one-sided MPCs and Euler inequalities. Keep taxes and market clearing explicit. |
| [Sequence-Space Jacobian 1.0.0](https://pypi.org/project/sequence-jacobian/1.0.0/) (MIT) | Use [household blocks and Jacobians](https://github.com/shade-econ/sequence-jacobian) as a comparison for a persistent-income HANK model. The reviewed wheel dates to January 2022. | Reproduce the environment separately. Match horizons, shock units, terminal conditions and constraint regimes. Compare derivative columns with opposite nonlinear shocks and reconcile household budgets. |
| [Dynare 7.2](https://www.dynare.org/download/) (predominantly GPL, MATLAB or Octave) | External reference process for the [RBC and NK systems](../src/qfe_infra/economics/dsge.py). Keep its software outside the distribution. | Match lead and lag conventions, initial states and shock variances. Compare determinacy, steady states and first-order responses, including indeterminate cases. Record the executable and model file versions. |
| [DSGE.jl 1.3.0](https://github.com/FRBNY-DSGE/DSGE.jl/blob/HEAD/Project.toml) (BSD-3-Clause) and [MacroModelling.jl 0.3.1](https://github.com/thorek1/MacroModelling.jl/blob/HEAD/Project.toml) (MIT) | Evaluate the first for an observable US DSGE system and the second for perturbation solutions against CE4. Start with one matched specification. | Compare observation equations, state timing, impulse responses and per-release log likelihoods on identical data. A model name alone cannot establish comparability. |
| [SciML OrdinaryDiffEq.jl 7.8.3](https://github.com/SciML/OrdinaryDiffEq.jl/blob/HEAD/Project.toml) (MIT) | Candidate for time integration after spatial discretization. Retain [CE3 state constraints](../src/qfe_infra/economics/continuous.py) and upwind generator checks. | Compare adaptive integration with a fixed-step reference and a small matrix exponential. Require nonnegative mass, unit total probability and separate time and space refinement. |
| [Optim.jl 2.3.2](https://github.com/JuliaNLSolvers/Optim.jl/blob/HEAD/Project.toml) (MIT) and [JuMP 1.33.0](https://github.com/jump-dev/JuMP.jl/blob/HEAD/Project.toml) (MPL-2.0) | Consider Optim for repeated smooth fits inside Julia and JuMP for explicit constrained programs. [Solver choice](https://jump.dev/JuMP.jl/stable/) remains separate. | Compare gradients, active constraints, infeasible cases and objective values against exhaustive small cases. Require a measured benefit after compilation and review the chosen solver's license. |

Julia package versions in this review come from project files inspected
on the review date. Branch links may move. They do not establish registered releases or
coexistence with the pinned Julia environment. Resolve and test candidates
in a separate project before changing the packaged manifest.

### Estimation, identification and prediction

| Candidate and upstream evidence | Decision and acceptance test |
| --- | --- |
| [Stan via CmdStanPy 2.0.0](https://pypi.org/project/cmdstanpy/2.0.0/) (BSD-3-Clause, Python ≥3.10), [PyMC 6.5.1](https://pypi.org/project/pymc/6.5.1/) (Apache-2.0, Python ≥3.12) and [Turing.jl 0.49.2](https://github.com/TuringLang/Turing.jl/blob/HEAD/Project.toml) (MIT) | Retain [CE6 quadrature](../src/qfe_infra/economics/estimation.py) for small grids. For a larger continuous posterior, first compare [CmdStanPy](https://mc-stan.org/cmdstanpy/) with a high-resolution integral on the same density. Include compiler and CmdStan versions. Consider [PyMC](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample.html) for a Python graph or [Turing](https://turinglang.org/docs/) for a differentiable Julia likelihood. Choose one after checking parameter recovery, prior sensitivity, divergences, effective sample size, chain mixing and predictive coverage. |
| [PyFixest 0.70.1](https://pypi.org/project/pyfixest/0.70.1/) (MIT, Python ≥3.11) | Consider [absorbed fixed effects and event studies](https://pyfixest.org/) for many groups or staggered adoption. First recover cohort effects with known heterogeneity. Match samples, singleton handling, controls, reference periods and finite-sample covariance corrections. Keep instrument validity and policy timing in the study. |
| [PyBLP](https://pyblp.readthedocs.io/en/stable/) (MIT) | Extend the existing [optional CE15 comparison](product_market.md) only when random tastes or micro moments matter. Keep conventional logit as a zero-dispersion check. The project specifies ownership, market size, excluded instruments and the accounting bridge. |
| [LightGBM 4.7.0](https://pypi.org/project/lightgbm/4.7.0/) ([MIT](https://github.com/lightgbm-org/LightGBM), Python ≥3.10) and [XGBoost 3.4.1](https://pypi.org/project/xgboost/3.4.1/) (Apache-2.0, Python ≥3.12) | Defer another boosting backend until a measured data size, memory or constraint requirement emerges. Compare with scikit-learn at the same tuning budget, point-in-time sample, validation cutoff and costs. Keep test labels out of early stopping. Record native threads and distinguish predictive loss from trading results. |

### Pricing, accounts and research agents

* **Dates and claims.** Keep the [corporate library assessment](corporate_finance.md#library-choices)
  for Arelle, accounting proxies and numpy-financial. The earlier NPV check
  used 1.0.0. [Version 1.1.0](https://pypi.org/project/numpy-financial/1.1.0/)
  requires Python 3.13 or newer. Use [QuantLib](https://www.quantlib.org/license.shtml)
  (BSD-3-Clause) as a comparison for the [curve bootstrap](../src/qfe_infra/derivatives/curves.py).
  Import plain cash flows and discount factors. Keep option ownership,
  exercise notices, margin and settlement in the account.
* **Portfolio construction.** Prefer a small, independently specified
  [quadratic program](https://www.cvxpy.org/examples/basic/quadratic_program.html)
  in CVXPY with Clarabel (both Apache-2.0) when checking convex objectives.
  Defer [Riskfolio-Lib 7.4.1](https://pypi.org/project/Riskfolio-Lib/7.4.1/)
  and [skfolio 1.17.11](https://pypi.org/project/skfolio/1.17.11/)
  (both BSD-3-Clause) until a specific risk measure or estimator is needed.
  Match loss signs, tail definitions, covariance normalization and cash weights.
  Sharing the same optimizer weakens an independence claim. Always reconstruct
  turnover, integer orders, fees and realized balances outside the optimizer.
* **Simulation.** Keep [native replay](native_replay.md) only on its measured
  domain. The [market review](audit/markets.md) needs actual queue, borrow
  and parent-order observations to support wider claims. A replacement
  matching engine needs independent event ordering, fill and latency checks.
  Neither an optimizer nor a pricing library establishes broker connectivity.
* **Agents.** Reuse the [MCP tools protocol](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
  and keep Python and CLI workflows usable without a model. Apply the
  [agent engineering criteria](llm_agents.md#技术基准与复用边界),
  [CS329Z project guidance](https://cs329z.stanford.edu/project.html) and
  [Codex loop description](https://openai.com/index/unrolling-the-codex-agent-loop/)
  to comparisons of recovery, cost and tool choice. Retain host-side grants
  and independent evaluation. The [existing evidence](audit/agents.md)
  gives no basis to expand a model's authority or to treat SDK calls as
  native model validation.

## Order of work

Resolve the [S8 stress cases](model_audit.md#two-reproducible-stress-tests)
with the current implementations first. Preserve the four comparisons as
controls. Prioritize changes that let an external project substitute its
own dated input or calibration. A second household model should use the
same test for availability, feasibility and independent replay as the first.
Once that works, select a specialist package against a concrete gap such as
heterogeneous substitution or irregular cash flows. Keep the existing
[policy-to-execution study](audit/integration.md) as the transfer check.

## Before adopting a dependency

1. Write down the smallest missing capability and its expected benefit.
   Fix units, timing, input versions, parameter transformations and failure
   cases. Start with the independent calculation and an error budget.
2. Compare on the same inputs. Include boundary cases, failed runs, time and
   peak memory. Preserve an alternative calculation when two packages share
   a backend. Decide whether the candidate improves correctness, supported
   assumptions or measured cost.
3. Keep optional imports local. Expose ordinary arrays, dated tables and
   diagnostics through existing interfaces. Record both the adapter and the
   underlying solver version. Retest archived examples, absence of the extra,
   supported Python versions and the [external project](../tests/test_flagship.py).
4. Review release activity, wheels, dependency conflicts and redistribution
   terms again at adoption. Keep country and industry data in the research
   project. A numerical comparison grants no rights to redistribute a fit
   or to access a holdout, a model service or an account.
