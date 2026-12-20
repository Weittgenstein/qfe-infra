# Economic models and structural estimation

[Model index](../models.md) · [Workflows](../workflows.md) · [Validation record](../validation.md)

- [What was known at a decision date?](#dated-observations)
- [How do households and firms respond?](#households-firms-and-policy)
- [How do portfolios, flows and information affect prices?](#equilibrium-prices-and-trading)
- [Which parameters and forecasts survive independent checks?](#estimation-and-validation)

Run linked examples from the checkout with its environment active, for example
`python examples/nowcast.py`. Follow [CE1 setup](../economics.md#ce1) for the
Julia solvers and [workflow dependencies](../workflows.md#economic-models-and-policy)
for Python. The [Julia project](../../src/qfe_infra/economics/julia/) contains
the numerical kernels. The linked Python modules specify inputs and checks.
Run individual tests with `python -m pytest -q tests/test_policy.py` or substitute
the linked test file.

**Synthetic** runs use supplied designs and calibrations. **Historical** results
below used local archives. Bring your own matching snapshots, release histories
and access rights. [Provider access](../configuration.md#control-external-access)
is separate from replay. Keep estimates with their input versions and cutoff.

## Dated observations

### Mixed-frequency GDP nowcasts · Phase 14A–B

The [monthly filter](../../src/qfe_infra/economics/nowcast.py) fixes factor
persistence at 0.6 by default. The [bridge study](../../src/qfe_infra/economics/study.py)
refits quarterly growth on signals available at each update. Run
[nowcast.py](../../examples/nowcast.py) for synthetic data or supply GDP,
industrial production and payroll vintages with `--fred`.

**Historical.** Across [264 updates](../economics.md#14b--离线-gdp-研究) the
model's MAE exceeded the expanding mean's, 4.689 versus 3.816 percentage points.
The ranking reversed for 30 final updates, 3.050 versus 3.802. The quarterly
interval included zero. [Timing tests](../../tests/test_nowcast_study.py)
check target maturity. Updates share targets within quarters.

### Policy surprises · Phase 14C

[Local projections](../../src/qfe_infra/economics/policy.py) interact a
policy surprise with the previous close's regime. Supply closing observations,
precise announcement times, uncontaminated consensus snapshots and dated
states from [nowcast.py](../../examples/nowcast.py). The [14C API](../economics.md#14c--政策意外与状态依赖响应)
reports responses per 25 basis points with HAC uncertainty.

**Synthetic.** The runnable example is [test_policy.py](../../tests/test_policy.py).
The test recovers impact slopes near 2 in weak states and −0.5 in strong
states and verifies the estimates by direct least squares. Daily macro
vintages lack intraday timing. A causal claim also requires orthogonality
to contemporaneous news and a defensible expectation measure.

### Firm margins · Phase 14D

Start with the [synthetic margin example](../../tests/test_firm_margins.py).
For your SEC Company Facts archive and trading sessions, adapt the
[fiscal calendar](../../examples/real_data_study.py) and enable `include_margins=True`
in `fiscal_year` as shown in the [14D example](../economics.md#14d--企业定价能力的会计代理).
[firm_margins](../../src/qfe_infra/economics/firms.py) uses dated disclosures
and computes trailing gross profit over trailing revenue.

**Historical.** AAPL's four FY2023 quarterly profits reconciled to the annual
filing. The trailing gross margin first appeared on 2023-11-06 at 44.13%.
The tests cover amendments and stale observations. This ratio alone cannot
identify a markup or cost pass-through.

### Investor demand elasticity · Phase 14E and CE1

The [holdings estimator](../../src/qfe_infra/economics/demand.py) instruments
log price with a supply shift after investor–asset and date effects. Empirical
use requires dated positive holdings, compatible splits and a credible exclusion
restriction. The [13F archive check](../public_surveys.md) alone supplies no such instrument.

**Synthetic.** [julia_demand.py](../../examples/julia_demand.py) generates a
balanced panel with true elasticity −1.2. [IV gave −1.258 versus OLS −0.458](../economics.md#需求的识别条件).
The [dated panel test](../../tests/test_demand.py) checks revision timing.
The [Julia replication](../../src/qfe_infra/economics/julia/demand.jl) checks
the [point estimate](../economics.md#ce1) after independent demeaning.
[Bridge tests](../../tests/test_julia_bridge.py) cover alignment. Cross-language
covariance verification remains open.

## Households, firms and policy

### Discrete household saving · CE2

[Aiyagari households](../../src/qfe_infra/economics/households.py) have log
utility, annual discount factor 0.96, two labor states and no borrowing.
[households.py](../../examples/households.py) runs a reference replication and
two grids with labor efficiency normalized to unit mean.

**Synthetic.** The [reference grid](../economics.md#ce2) produced capital
7.41787 with substantial mass at its upper bound. On normalized grids the
annual net rate gap between value function iteration and the endogenous grid
method fell from 3.272 to 0.919 basis points.
[Tests](../../tests/test_households.py) check policies, stationary mass and clearing.
The grids use teaching calibrations.

### Continuous household saving · CE3

The [Huggett and Aiyagari benchmarks](../../src/qfe_infra/economics/continuous.py)
combine risk aversion 2 with Poisson job transitions. Debt clears at zero net
supply in Huggett. Aiyagari capital earns its marginal product less depreciation.
[continuous.py](../../examples/continuous.py) varies both asset nodes and time steps.

**Synthetic.** [Generator and distribution checks](../../tests/test_continuous.py)
verify borrowing constraints and probability conservation. On the
[Huggett grids](../economics.md#ce3) the mean interior Euler error fell from
0.00457 to 0.00137, while the maximum rose near the borrowing boundary.
Average improvement leaves local accuracy unresolved.

### Representative-agent DSGE · CE4

[dsge.py](../../examples/dsge.py) compares linear and nonlinear responses to a
technology shock in a fixed-labor real business cycle (RBC) model and a policy
shock in a sticky-price New Keynesian model. The [calibrations](../../src/qfe_infra/economics/dsge.py)
share a quarterly discount factor of 0.99 and a 400-period horizon.

**Synthetic.** [Tests](../../tests/test_dsge.py) check determinacy, steady states
and equilibrium paths. [Halving the shocks](../economics.md#ce4) reduced the
maximum approximation errors by factors of 4.0022 and 3.9890. These paths assume
no further surprises and leave stochastic risk corrections open.

### Heterogeneous-agent New Keynesian responses · CE5

[hank.py](../../examples/hank.py) solves one- and two-asset overlapping
generations economies. The [life-cycle design](../../src/qfe_infra/economics/hank.py)
assigns eight household types discount factors from 0.91 to 0.98. Each lives
for two model periods with uninsurable retirement risks.

**Synthetic.** [Tests](../../tests/test_hank.py) check 12-period sequence-space
responses and six consumption channels against independent derivatives,
equilibrium restrictions and nonlinear perturbations. The maximum derivative
difference in the [two-asset case](../economics.md#ce5) was 3.26e−8.
These local responses depend on the specified policy rule and active constraints.

### Household interest rate exposure · CE12

[macro_finance.py](../../examples/macro_finance.py) changes who receives
rate-linked transfers in [two-asset HANK](../../src/qfe_infra/economics/macro_finance.py).
**Synthetic.** Making low-income types pay more under tightening deepened the
initial consumption decline. [Budget and derivative tests](../../tests/test_macro_finance.py)
check [15 matched paths](../macro_finance.md#离线结果).

**Historical inputs.** Supply the pinned [2022 SCF](../public_surveys.md) archive
to [reprice fixed holdings](../../src/qfe_infra/economics/survey_exposure.py).
Under the model's reset scenario, average interest income net of debt costs
[changed by +117.37 or −133.93 dollars](../macro_finance.md#可选调查对照)
depending on repricing assumptions. [Survey checks](../../tests/test_survey_exposure.py)
verify aggregation. The survey cannot establish consumption responses.

### Corporate investment and financing · CE9

[investment.py](../../examples/investment.py) solves an eight-year
[owner problem](../../src/qfe_infra/economics/investment.py) with irreversible
investment, adjustment costs and annual equity financing limits. Reoptimize the
capital path when the limit changes.

**Synthetic.** At productivity 0.8 and initial capital 0.5, a cap of 0.05 model
dollars [reduced first-year investment](../investment.md#融资比较与-ce10-接口)
from 0.51670 to 0.31548. [Tests](../../tests/test_investment.py) check funding,
capital accumulation and shadow values. The first-year multiplier measures a
local relaxation. Removing all future caps requires a new solution.

## Equilibrium prices and trading

### Consumption claims and pricing kernels · CE7

[equilibrium.py](../../examples/equilibrium.py) solves [Lucas trees with additive
or recursive utility](../../src/qfe_infra/economics/equilibrium.py) and a
[two-household exchange economy](../../src/qfe_infra/economics/exchange.py)
with borrowing limits. **Synthetic.** At risk aversion 5 the independent-growth
[additive benchmark](../equilibrium.md#ce7ad--消费索取权) gives a price–dividend
ratio of 29.987362. Check [optimality](../../tests/test_equilibrium.py) and
[market clearing](../../tests/test_exchange.py) separately.

**Historical.** Supply a three-stock snapshot and GDP vintages for the
[held-out kernel comparison](../equilibrium.md#ce7f--留出-euler-误差).
[Training excludes the test asset](../../tests/test_kernels.py). Absolute mean
Euler errors were 0.10018 and 0.09984 for structural and empirical kernels.
Four AMZN quarters in 2024, selected survivors and a GDP consumption proxy limit inference.

### Portfolio flows and market clearing · CE10

[asset_demand.py](../../examples/asset_demand.py) links CE9 firm values to
[two funds choosing among 24 stocks and cash](../../src/qfe_infra/economics/asset_demand.py).
The calibration sets substitution elasticities to 1.4 and 2.1. The study
estimates them with supply instruments and clears fixed share supplies after flows.

**Synthetic.** [Identification tests](../../tests/test_asset_demand.py) challenge
weak instruments and exclusion violations. Across [eleven scenarios](../asset_demand.md#离线核验)
the largest relative clearing error was 8.59e−13. Replacing true elasticities
with estimates changed individual stock responses by up to 14.89 basis points
in the transfer comparison. Precise clearing leaves parameter uncertainty.

### Trading crowding · CE8

[crowding.py](../../examples/crowding.py) solves a deterministic
[mean field liquidation game](../../src/qfe_infra/economics/crowding.py).
Three inventory groups form an atomless population. Agents take aggregate
trading speed as given when balancing execution costs and inventory penalties.

**Synthetic.** [Tests](../../tests/test_crowding.py) check the fixed point,
unilateral deviations and the independent optimum at zero interaction. On the
[64-step grid](../crowding.md#验收和边界) raising aggregate impact from 0 to 0.2
changed initial mean speed from −0.91782 to −1.15562 shares per day.
A strategic trader with market power would face different optimality conditions.

### Adverse selection and auctions · Phase 14E and CE11

[Binary learning](../../src/qfe_infra/economics/information.py) prices each
order sign by conditional expectation. [liquidity.py](../../examples/liquidity.py)
adds processing costs and a separate [Gaussian auction](../../src/qfe_infra/economics/liquidity.py).
**Synthetic.** With values 80 and 120 equally likely, 40% informed arrivals and
zero costs, the [first spread](../liquidity.md#二元价值与连续到达的订单)
was 16 model dollars. [Tests](../../tests/test_liquidity.py) check dealer transfers and auction slopes.

**Historical.** [taq_spreads.py](../../examples/taq_spreads.py) needs the local
[Daily TAQ sample](../taq_spreads.md) for 2026-07-01. Removing AA reversed the sign of the
trade-weighted five-minute realized spread. One day of inferred signs cannot
identify the informed share.

## Estimation and validation

### Structural shock recovery · CE6

[structural_estimation.py](../../examples/structural_estimation.py) estimates
persistence and innovation scale using [Gaussian filtering](../../src/qfe_infra/economics/measurement.py)
and [posterior quadrature](../../src/qfe_infra/economics/estimation.py).
**Synthetic.** [Independent conditioning](../../tests/test_measurement.py)
checks likelihoods. Across five [RBC and finite HANK paths](../economics.md#参数恢复与先验敏感性)
the maximum persistence error after 320 periods was 0.1004 for posterior means.

**Historical.** With `--fred` and local GDP vintages, the
[RBC replay](../../src/qfe_infra/economics/structural_study.py) updates
posterior weights after each first release. Against a [frozen AR(1)](../../tests/test_structural_study.py)
over [30 quarters](../economics.md#按-gdp-首发版本回放), the MAE difference
was −0.638 percentage points. Its 95% block interval included zero.
Measurement noise is fixed.

### Inference from misclassified trades · CE13

[structural_inference.py](../../examples/structural_inference.py) uses the
CE11 binary model to compare simulated moments, indirect inference and two
priors under [known sign error rates](../../src/qfe_infra/economics/structural_inference.py).

**Synthetic.** [Coverage tests](../../tests/test_structural_inference.py)
use an enumerable sampling distribution. With 60% informed arrivals and 40%
misclassification, the uniform and low-share priors produced intervals
covering the truth in [500 and zero of 500 trials](../structural_inference.md#离线复核),
respectively. At 50% misclassification the data provide no information about
the share. The experiment estimates no historical trading parameters.

### Frozen GDP forecasts and decisions · CE14

[empirical_validation.py](../../examples/empirical_validation.py) defaults to
synthetic data. Supply GDP vintages with `--fred` for [historical replay](../empirical_validation.md#离线复现).
After 16 training quarters the [comparison](../../src/qfe_infra/economics/empirical_validation.py)
freezes both RBC posterior mixtures and AR(1) coefficients. Updates change only
filtered states, covariances and lags. [Tests](../../tests/test_empirical_validation.py)
verify the shared scoring calendar and revision handling.

**Historical forecasts, synthetic decisions.** Across [25 first releases](../empirical_validation.md)
the RBC minus AR(1) MAE difference was −0.679 percentage points and the net
utility difference was +1.151. Both 95% intervals included zero. CE6 had
already used these vintages, limiting claims of independent confirmation.
