# Empirical models and learning

[Model index](../models.md) · [Workflows](../workflows.md)

Start with [signals and inference](#signals-and-inference), [pricing](#pricing-excess-returns),
[forecasting](#learning-from-dated-observations), [control](#learning-decisions)
or [search](#evaluating-a-search). Run linked scripts with Python from the
checkout root. Their defaults use synthetic inputs. Historical comparisons
require the indicated archives. Each result below belongs to its own design.

## Signals and inference

### Market and accounting characteristics

The [factor library](../../src/qfe_infra/factors/builtin.py) fixes the
windows for 30 market signals and 11 optional accounting ratios. For example,
`MOM_252_21` compounds 231 returns with a 21-session lag.
[Quarterly inputs](../../src/qfe_infra/fundamentals/panel.py) enter strictly
after both publication and availability. Supply raw bars, corporate actions,
membership histories and original filing versions for a historical study.

**Synthetic.** Run [evaluate_factors.py](../../examples/evaluate_factors.py)
with [`--demo-statements`](../fundamentals.md#研究滚动训练和组合比较).
[Formula checks](../../tests/test_builtin_factors.py) and
[revision tests](../../tests/test_fundamentals.py) cover splits, late filings
and stale ratios. [Rank correlations and grouped returns](../research.md#diagnostics)
use [gross labels](../../src/qfe_infra/research/labels.py) from open
*t+1* to open *t+1+h* after a signal at close *t*. Missing delisting
payouts can bias them.

### Panel inference and time series

The [factor study](../../src/qfe_infra/econometrics/study.py) estimates
two-way fixed effects on mature labels. A separate frozen pooled regression
predicts returns. The Diebold–Mariano comparison averages loss differences
within sessions before estimating serial dependence. Provide a dated panel
and continuous return history for the selected security.

**Synthetic and historical.** [econometric_study.py](../../examples/econometric_study.py)
with [`--series-symbol DEMO00`](../econometrics.md#运行一次完整的因子研究)
adds AR forecasts, GARCH and EWMA variances. The
[time-series API](../../src/qfe_infra/econometrics/timeseries.py)
also supports VAR and Engle–Granger tests. Check
[dummy-variable OLS](../../tests/test_econometrics_panel.py) and
[variance recursions](../../tests/test_econometrics_time.py). The
[three-stock Tiingo run](../validation.md#december-13) used validation data
from selected survivors. Its loss comparison excludes execution costs.

### Identification and dynamic responses

[Two-stage least squares, difference-in-differences and local projections](../../src/qfe_infra/econometrics/causal.py)
estimate distinct causal designs. Users must justify the exclusion restriction,
parallel trends for the common treatment date, or the shock timing and
exogeneity for each response horizon.

**Synthetic.** The [identification tests](../../tests/test_econometrics_causal.py)
recover an IV coefficient within 0.1 of 2 and check the event path against
group means. For an economic application, [julia_demand.py](../../examples/julia_demand.py)
compares the demand slope across languages after [CE1 setup](../economics.md#ce1).
Agreement checks the estimator. Validity of a real supply instrument still
requires [economic assumptions](../econometrics.md#识别与因果估计).

## Pricing excess returns

### Two-pass risk prices

[Fama–MacBeth regressions](../../src/qfe_infra/asset_pricing/two_pass.py)
use trailing betas at formation and realized excess returns one period later.
Supply aligned factors, excess returns and optional lagged states. The
[evaluation](../../src/qfe_infra/asset_pricing/evaluation.py) freezes
premium coefficients while allowing betas to update.

**Synthetic.** [asset_pricing.py](../../examples/asset_pricing.py) uses a
126-session window. On four held-out assets over 360 later dates, the
[reported pricing errors](../asset_pricing.md#运行离线研究) had RMS values
of 6.63 bp unconditionally and 4.64 bp conditionally. A lagged state enters
the generator itself. [Independent regressions](../../tests/test_asset_pricing.py)
check both passes and HAC inference.

### Spanning and linear discount factors

[Spanning](../../src/qfe_infra/asset_pricing/moments.py) tests traded
factor intercepts jointly. A centered linear stochastic discount factor (SDF)
uses [two-step GMM](../../src/qfe_infra/econometrics/gmm.py) and frozen
training means. Realized Euler products measure ex-post pricing errors.
[Known-kernel tests](../../tests/test_pricing_moments.py) check identification
and the covariance calculation.

**Historical.** Use the [snapshot command](../asset_pricing.md#运行离线研究)
for [asset_pricing.py](../../examples/asset_pricing.py) with `--moments-only`.
One Tiingo replay assumed zero cash return and used AAPL as factor, MSFT
for fitting and AMZN for evaluation. Exact identification leaves no Hansen
J test. One training stock cannot support a cross-sectional intercept and slope.

### Monthly industry portfolios

The [monthly comparison](../../src/qfe_infra/asset_pricing/empirical.py)
estimates risk prices on 25 size–value portfolios and scores 49 industries.
Two rolling 60-month windows use data through month *t−2* for target month *t*.

**Historical.** Supply the [French files](../empirical_pricing.md#离线复现)
to [empirical_pricing.py](../../examples/empirical_pricing.py) via `--french`.
Over 605 common months, adding size and value raised the RMS of industry
mean errors by [4.177 bp per month](../empirical_pricing.md#风险价格与评分日历).
The paired 95% block interval spanned −4.189 to +8.694 bp.
[Window and resampling checks](../../tests/test_empirical_pricing.py)
cannot recover original releases from one revised vintage.

## Learning from dated observations

### Walk-forward linear and tree models

[Validation MSE](../../src/qfe_infra/ml/models.py) selects among OLS,
ridge, lasso, elastic net, random forests and gradient boosting.
[Rolling fits](../../src/qfe_infra/ml/rolling.py) update the scaler and
estimator every 20 sessions in the demo. Supply dated features and retain
each fitted pipeline with its input snapshot for [archive verification](../ml.md#8e-本地归档和复核).

**Synthetic.** The [six-account example](../../README.md#six-account-study)
uses [compare_models.py](../../examples/compare_models.py) with revised
statements and generated sectors. [Tests](../../tests/test_ml_models.py)
perturb later data and verify earlier predictions. Its 118 evaluation sessions
per account check alignment and replay. Real sector constraints need dated
classifications.

### Sequence forecasts and neural pricing moments

[GRU forecasts](../../src/qfe_infra/ml/advanced_neural.py) use four-day
sequences per stock with optional receive-time book features. A separate
positive neural SDF fits unconditional Euler moments on three assets using
realized states. New applications require suitable book histories or pricing
states and test assets respectively.

**Synthetic.** In [advanced_models.py](../../examples/advanced_models.py),
all four paired loss intervals against ridge included zero. The separate
five-state [pricing experiment](../advanced_models.md#离线验证) reported
held-out Euler RMS of 0.000599 for the network and 0.001626 for linear GMM.
[Tests](../../tests/test_advanced_models.py) isolate test dates and assets.
One simulation cannot rank these methods in markets.

## Learning decisions

### Finite horizons and bounded actions

[Temporal-difference and Q-learning](../../src/qfe_infra/learning/mdp.py)
use a five-period switching problem. A separate
[PPO and SAC benchmark](../../src/qfe_infra/learning/gradients.py) uses
bounded Gaussian policy transformations and a quadratic objective. Both
provide their own dynamics, rewards and seed schedules.

**Synthetic.** [learning_basics.py](../../examples/learning_basics.py)
supports `--study mdp` and `--study gradients`.
[Backward induction](../../tests/test_learning_mdp.py) gives a fully observed
optimum of 4.7 points. [Gradient checks](../../tests/test_learning_gradients.py)
use finite differences. The [continuous study](../learning_basics.md#有界连续动作)
matches interaction counts across learners. Compute costs differ.

### Offline policies and counterfactual values

[Tabular IQL and CQL](../../src/qfe_infra/learning/offline.py) learn
from fixed trajectories. Evaluating a new policy requires action logs with
credible behavior probabilities, sufficient support, no hidden confounding
and stable dynamics. Daily prices alone cannot supply these inputs.

**Synthetic.** Run [learning_basics.py](../../examples/learning_basics.py)
with `--study offline`. For CQL, [doubly robust evaluation](../learning_basics.md#固定日志和反事实估值)
gave about 4.693 points against 4.696 in direct simulation. The
[support checks](../../tests/test_learning_offline.py) withhold estimates
when overlap or effective sample size fails.

### Consumption, hedging and recursive welfare

[learning_control.py](../../examples/learning_control.py) fits three
policies with separate objectives. [Bellman updates](../../src/qfe_infra/learning/continuous.py)
use simulated wealth transitions. [Neural hedges](../../src/qfe_infra/learning/hedge.py)
adjust discrete Delta for a short call. A [welfare tree](../../src/qfe_infra/learning/welfare.py)
learns branch probabilities from income and return draws. Each exercise fixes
preferences or contract terms before fitting.

**Synthetic.** [Martingale tests](../../tests/test_learning_continuous.py)
reject a deliberately distorted value path in the fine-grid benchmark.
On 512 [held-out hedge paths](../learning_control.md#神经对冲), REINFORCE
slightly reduced RMS loss relative to Delta but raised average tail loss
across all three seeds. The objective matters.

### Routing and market making

[Routing](../../src/qfe_infra/learning/execution.py) penalizes unfinished
orders. [Quoting](../../src/qfe_infra/learning/making.py) constrains
inventory to two lots in either direction. Both estimate policies by replaying
actions against common shocks. Queue priority, fees and latency are prescribed.

**Synthetic.** In [learning_execution.py](../../examples/learning_execution.py),
[latency stress](../learning_execution.md#执行与路由) cut learned completion
rates to 21.88–23.44% despite lower raw shortfall. Under adverse selection,
learned quotes lost money on average. [Fill checks](../../tests/test_learning_execution.py)
and [queue tests](../../tests/test_learning_making.py) use simulated orders.
Real calibration requires event-level order flow and latency data.

### Competition and unilateral deviations

[Two games](../../src/qfe_infra/learning/competition.py) vary a buyer's
policy in a FIFO book and a trader's speed in a ten-person market. The
researcher supplies opponent rules and shock distributions. Policies train
against fixed or adaptive opponents before [paired comparisons](../../tests/test_learning_competition.py)
on 32 fresh paths.

**Synthetic.** In [learning_competition.py](../../examples/learning_competition.py),
one learner facing an adaptive supplier could save
[0.9375 ticks](../learning_competition.md#fifo-订单簿) by switching rules.
The continuous market measures losses in dollars and omits queues. Testing
two alternative deviations cannot certify Nash equilibrium.

## Evaluating a search

### Declared factor families

The [registry](../../src/qfe_infra/experiments/registry.py) records
the proposal family before scoring. [Discovery](../../src/qfe_infra/experiments/discovery.py)
screens [typed expressions](../../src/qfe_infra/factors/expressions.py)
on mature training labels, applies [Holm and joint block corrections](../../src/qfe_infra/experiments/multiplicity.py)
across the full family and reselects at validation refits.
[discover_factors.py](../../examples/discover_factors.py) stops at
[frozen selection](../../tests/test_discovery.py) by default. Opening the
holdout requires separate authorization.

**Synthetic and historical.** The [recorded studies](../experiments.md#phase-13g--冻结留出与账本核对)
replayed the baseline plus 12 candidates and retained `REV_5` on validation
MSE in both cases. Replicating the historical check needs the original
three-stock Tiingo snapshot. Its survivor sample limits inference.

### Adaptive expression proposals

A [policy gradient](../../src/qfe_infra/learning/factor_search.py) updates
proposal weights from incremental training loss reductions. Each declared
seed gets six attempts over a 36-expression grammar. To model search under
the null, repeat the whole adaptive procedure on fresh labels.

**Synthetic.** [learning_factors.py](../../examples/learning_factors.py)
supports `--replay` with the original `events.jsonl`.
[Replay tests](../../tests/test_learning_factor_search.py) guard the proposal
sequence. [Joint calibration](../learning_factors.md#多重检验与完整噪声重搜)
reduced paths with a false rejection from 26 to 8 among 200 audit paths.
The simulation fixes the feature matrix and varies labels only.

### Sharpe selection and dependence

[search_reliability.py](../../examples/search_reliability.py) freezes
12 candidates, costs and a validation calendar. Use a private snapshot or
the generated panel. [Diagnostics](../../src/qfe_infra/experiments/diagnostics.py)
compare deflated Sharpe ratios (DSR), dependence adjustments and symmetric
splits for estimating backtest overfitting. The holdout remains sealed.

**Historical and synthetic.** The [three-survivor replay](../reliability.md#2026-12-15-离线复核)
gave the validation winner a DSR of 0.6260. In the separate
[10,000-path checks](../reliability.md#追加的模拟精度检查), DSR false
alarms rose from 0.09% under independence to 6.31% under correlated AR noise.
[Formula tests](../../tests/test_search_diagnostics.py) cannot guarantee
error control for arbitrary return processes.
