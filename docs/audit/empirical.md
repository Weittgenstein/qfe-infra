# Empirical models and learning

[S8 audit](../model_audit.md) · [Model index and reproduction guides](../models/empirical.md)

Each assessment distinguishes the estimator from the available evidence
for using it. The [recorded runs](../validation.md) range from exact
solutions of small control problems to historical portfolio comparisons.
The proposed checks target additional failure modes. The research project
defines its universe, identification assumptions and decision costs.

## Signals and inference

### Market and accounting characteristics

**Extend** [forward returns](../../src/qfe_infra/research/labels.py) to
represent dated terminal payouts. [Factor tests](../../tests/test_builtin_factors.py)
cover window conventions and [filing tests](../../tests/test_fundamentals.py)
check revision timing. Even with accurate [characteristics](../../src/qfe_infra/factors/builtin.py),
requiring a [tradable exit open](../../tests/test_research_labels.py)
can exclude delisted firms. Compare otherwise
identical paths ending in a cash acquisition and an unresolved suspension
after a split. Require the first payoff to match an independent ledger
and the second to remain unscored with a recorded reason.

### Panel inference and time series

**Validate** [two-way fixed effects](../../src/qfe_infra/econometrics/panel.py)
under uneven attrition. [Dummy-variable regressions](../../tests/test_econometrics_panel.py)
and [variance recursions](../../tests/test_econometrics_time.py) check
calculations. The [historical study](../econometrics.md) used three
selected survivors and a separate pooled forecast. Simulate overlapping
labels with known slopes and common volatility shocks. Vary the number
of firms and missing dates. Report interval coverage for the slopes
and the rejection rate for equal predictive loss after averaging within
sessions.

### Identification and dynamic responses

**Extend** [difference-in-differences](../../src/qfe_infra/econometrics/causal.py)
beyond a common adoption date. [Synthetic checks](../../tests/test_econometrics_causal.py)
recover group contrasts and an instrumental variables slope within 0.1
of 2. Exclusion, parallel trends and exogenous shocks for local projections
each require their own justification. For staggered adoption, compare
[cohort and date effects](https://arxiv.org/abs/1803.09015) with known
heterogeneous effects and independently aggregate by event time. Withhold
contrasts once eligible comparison groups disappear.

## Pricing excess returns

### Two-pass risk prices

**Validate** [rolling two-pass estimates](../../src/qfe_infra/asset_pricing/two_pass.py)
under noisy first-stage betas. [Independent regressions](../../tests/test_asset_pricing.py)
check the timing and HAC calculations. The [synthetic experiment](../asset_pricing.md)
gave conditional and unconditional RMS errors of 4.64 and 6.63 bp on four
held-out assets. The generator includes the conditioning state. Following
[Shanken and Zhou](https://www.nber.org/papers/w12055), simulate correctly
specified and misspecified models, vary exposure dispersion, refit both
passes and measure risk premium interval coverage.

### Spanning and linear discount factors

**Retain** the [joint intercept and linear moment tests](../../src/qfe_infra/asset_pricing/moments.py)
with frozen training means for the discount factor. [Known-kernel tests](../../tests/test_pricing_moments.py)
check covariance and rank. The three-stock [historical example](../asset_pricing.md)
assumed a zero cash rate and used one stock for fitting. Exact identification
precludes a Hansen J test. A linear kernel may also be negative. Stress
near-collinear exposures, report conditioning and check the sign of
realized kernels separately from pricing errors.

### Monthly industry portfolios

**Extend** the [monthly study](../../src/qfe_infra/asset_pricing/empirical.py)
to multiple release vintages. [Window tests](../../tests/test_empirical_pricing.py)
check the assumed one-month release lag. For target month t, forecasts
formed at t−1 use observations through t−2. Adding size and value raised RMS mean
pricing errors across 49 industries by [4.177 bp per month](../empirical_pricing.md)
over 605 common months. The paired 95% interval of −4.189 to +8.694 bp
conditions on one archive. Introduce a dated correction to a training
portfolio and verify that all earlier forecasts remain identical.

## Learning from dated observations

### Walk-forward linear and tree models

**Retain** [rolling fits](../../src/qfe_infra/ml/rolling.py) with mature
labels and [validation loss selection](../../src/qfe_infra/ml/models.py).
[Perturbation tests](../../tests/test_ml_models.py) protect earlier
predictions. The [six-account study](../../README.md#six-account-study)
used generated sectors and 118 evaluation sessions per account. Sector
exposures in real applications depend on dated classifications. Move
a reclassification across a refit date, reconstruct the affected fold
independently and check prediction timing, turnover and costs under a
fixed allocation rule.

### Sequence forecasts and neural pricing moments

**Validate** [sequence forecasts and positive discount factors](../../src/qfe_infra/ml/advanced_neural.py)
separately. [Tests](../../tests/test_advanced_models.py) isolate dates
and assets. All four paired forecast loss intervals against ridge included
zero. The [five-state simulation](../advanced_models.md) gave neural
and linear Euler RMS errors of 0.000599 and 0.001626. Delay book messages
and verify four-day inputs at receipt time. For pricing, repeat the fit
across seeds and independently generated test assets, reporting the full
distribution of moment errors.

## Learning decisions

### Finite horizons and bounded actions

**Reference only** for the [five-period switching problem](../../src/qfe_infra/learning/mdp.py)
and [bounded quadratic control](../../src/qfe_infra/learning/gradients.py).
[Backward induction](../../tests/test_learning_mdp.py) yields 4.7 points
with full observation. [Finite differences](../../tests/test_learning_gradients.py)
verify policy gradients. The small state space and prescribed rewards make
these useful checks on learning algorithms. Vary horizon and action bounds,
compare returns with independently solved optima, and report both wall
time and interactions in the [learner comparison](../learning_basics.md).

### Offline policies and counterfactual values

**Reference only** for [tabular offline learning](../../src/qfe_infra/learning/offline.py).
[Sequential doubly robust estimation](https://proceedings.mlr.press/v48/jiang16.html)
gave 4.693 points against 4.696 in [direct CQL simulation](../learning_basics.md).
Full-trajectory importance weights had an effective sample size of 258
across 8,192 evaluation logs.
[Support checks](../../tests/test_learning_offline.py) cannot establish
absence of hidden confounding. Vary behavior probabilities while preserving
overlap and compare bias with direct simulation, then introduce a hidden
driver of actions and rewards to measure the resulting failure.

### Consumption, hedging and recursive welfare

**Reference only** for [simulated wealth control](../../src/qfe_infra/learning/continuous.py),
[short-call hedging](../../src/qfe_infra/learning/hedge.py) and
[recursive welfare](../../src/qfe_infra/learning/welfare.py) under specified
preferences and return laws. [Martingale checks](../../tests/test_learning_continuous.py)
detect a distorted value path. Across three seeds on 512
[held-out paths](../learning_control.md), REINFORCE slightly reduced RMS loss versus
Delta and increased mean loss in the worst 5%. Stress volatility and transaction costs jointly in the
[hedge replay](../../tests/test_learning_hedge.py). Estimate paired
uncertainty for both losses against Delta before judging a policy under a
declared objective.

### Routing and market making

**Reference only** for [routing](../../src/qfe_infra/learning/execution.py)
and [inventory-constrained quoting](../../src/qfe_infra/learning/making.py)
with prescribed fees, queues and latency. [Fill tests](../../tests/test_learning_execution.py)
and [queue tests](../../tests/test_learning_making.py) exercise simulated
events. Under [latency stress](../learning_execution.md), learned completion
fell to 21.88–23.44% despite lower raw shortfall. On independent order
logs compare predicted and observed fill probabilities by latency and
queue position. Score missed quantity and terminal inventory alongside
executed cost.

### Competition and unilateral deviations

**Reference only** for the [FIFO buyer and speed games](../../src/qfe_infra/learning/competition.py).
The [paired tests](../../tests/test_learning_competition.py) use prescribed
opponents. On 32 fresh paths, one buyer facing an adaptive supplier could
save [0.9375 ticks](../learning_competition.md) by changing rules. Two
candidate deviations give limited evidence about equilibrium. Freeze
opponent policies in a tractable game, solve a best response independently
and check how much of its expected gain the restricted search captures.

## Evaluating a search

### Declared factor families

**Retain** [preregistered screening](../../src/qfe_infra/experiments/discovery.py)
and [family corrections](../../src/qfe_infra/experiments/multiplicity.py)
for a fixed universe of hypotheses. Joint sign randomization assumes
blockwise sign symmetry under the null. [Freeze tests](../../tests/test_discovery.py)
guard selection. The [historical comparison](../experiments.md) retained
REV_5 on three survivors. Add untestable candidates to a synthetic family,
permute its order and verify adjusted probabilities against a hand
calculation that preserves the declared family size. Keep the holdout
sealed.

### Adaptive expression proposals

**Validate** the [adaptive search](../../src/qfe_infra/learning/factor_search.py)
under changing feature distributions. Each seed has six attempts over
36 expressions. [Replay checks](../../tests/test_learning_factor_search.py)
reconstruct proposal order. With features fixed, [joint calibration](../learning_factors.md)
across both generators and both seeds reduced the number of synthetic
paths with a false rejection from 26 to eight out of
200. Regenerate features and null labels with serial dependence and regime
changes. Repeat the entire search per path and report interval estimates
for familywise error.

### Sharpe selection and dependence

**Validate** [deflated Sharpe and overfitting diagnostics](../../src/qfe_infra/experiments/diagnostics.py)
under the dependence expected in the proposed family. [Formula tests](../../tests/test_search_diagnostics.py)
check implementation. Among [10,000 null paths per design](../reliability.md),
false alarms rose from 0.09% with independent noise to 6.31% with
contemporaneous correlation 0.5 and AR coefficient 0.3. Repeat selection
with heavy-tailed shocks and unequal persistence. Compare empirical
rejection rates with the declared threshold and distinguish symmetric
split diagnostics from forward validation.
