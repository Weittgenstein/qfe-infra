# Economic models and structural estimation

[S8 audit](../model_audit.md) · [Model index and reproduction guides](../models/economics.md)

The most immediate US applications are a dated household distribution and
a reproducible GDP forecast. The [reference model levels](../reference_models.md)
apply to particular calibrations and fits. A successful L1 equilibrium check
alone says little about the empirical fit of a user's L3 specification.
Numbers below come from the linked studies and [recorded checks](../validation.md).
The proposed tests describe further work.

## Dated observations

### Mixed-frequency GDP nowcasts · Phase 14A–B

**Extend** the [one-factor filter and quarterly bridge](../../src/qfe_infra/economics/nowcast.py).
[Independent conditioning and replay](../../tests/test_nowcast.py) support the
information clock. Unit loadings and fixed measurement variances limit adaptation.
Four [historical forecasts](../economics.md#14b--离线-gdp-研究) fell below
−100% in 2020Q2. Compare a log-growth specification and a volatility model
motivated by the [New York Fed nowcast](https://www.newyorkfed.org/research/policy/nowcast.html)
against the unchanged linear forecast and expanding mean. Require valid
growth support and score coverage and error by quarter. The 264 updates
share just 30 outcomes.

### Policy surprises · Phase 14C

**Validate** [state-dependent local projections](../../src/qfe_infra/economics/policy.py)
before attributing responses to policy. [Synthetic tests](../../tests/test_policy.py)
recover both slopes per 25 bp surprise. The caller supplies a complete calendar.
An omitted meeting can look like a zero shock. Reconcile events against a
separate release list, require pre-announcement forecasts and rerun the
study with a control for [central bank information shocks](https://www.ecb.europa.eu/press/conferences/shared/pdf/20180925_annual_research_conference/jarocinski_conference_paper.pdf).
Report sensitivity to event windows and regime age. Daily vintages alone
cannot establish intraday identification.

### Firm margins · Phase 14D

**Retain** the [accession-based gross margin](../../src/qfe_infra/economics/firms.py)
as a descriptive ratio. [Tests](../../tests/test_firm_margins.py) check
amendments, revenue weighting and expiry. The [FY2023 AAPL reconciliation](../economics.md#14d--企业定价能力的会计代理)
covers one fiscal year. A change in product mix can move the ratio at
constant markups. For additional issuers reconcile cumulative costs to the
annual filing and require gaps to remain visible after a change in cost
classification. Structural markup inference needs its own cost and demand model.

### Investor demand elasticity · Phase 14E and CE1

**Extend** the [positive-holdings IV estimator](../../src/qfe_infra/economics/demand.py).
The [Julia comparison](../economics.md#ce1) matched the slope within
6.27e−14 on 2,016 synthetic rows. [Revision checks](../../tests/test_demand.py)
protect dated selection. Explicit investor–asset dummies impede scaling and
log quantities exclude entry and exit. Compare absorbed effects to the
explicit estimator on unbalanced panels, including two-way clustered
covariances and degrees of freedom. Measure peak memory as pairs increase.
Historical use still needs an independently justified supply instrument.

## Households, firms and policy

### Discrete household saving · CE2

**Extend** the [annual Aiyagari benchmark](../../src/qfe_infra/economics/households.py).
The [Julia solver](../../src/qfe_infra/economics/julia/households.jl) assumes two
labor states. The [replication](../economics.md#ce2) puts 11.1% of households at
the asset ceiling. Separate normalized grids narrow the VFI–EGM rate gap
to 0.919 bp at 401 nodes. Preserve the [independent Bellman checks](../../tests/test_households.py)
when generalizing transition matrices. Vary the asset ceiling separately from
resolution and require stable wealth quantiles. US income dynamics need
longitudinal evidence or explicit assumptions.

### Continuous household saving · CE3

**Validate** local accuracy near the borrowing floor. The [continuous-time checks](../../src/qfe_infra/economics/continuous.py)
use two income states with Poisson transitions. [Tests](../../tests/test_continuous.py)
verify generators, probability conservation and equilibrium. Over 101 to 401
nodes the [Huggett mean interior Euler error](../economics.md#ce3) fell
from 0.00457 to 0.00137 while the maximum rose from 0.0183 to 0.0307.
Compare locally refined grids at common asset levels, track the mass exposed
to large residuals and bound changes in consumption near the floor.

### Representative-agent DSGE · CE4

**Retain** the [fixed-labor RBC and sticky-price New Keynesian cases](../../src/qfe_infra/economics/dsge.py)
as quarterly perturbation benchmarks. [Determinacy and path tests](../../tests/test_dsge.py)
exercise the Taylor rule and equilibrium restrictions. Halving each shock
reduced [linearization error](../economics.md#ce4) roughly fourfold under
perfect foresight following impact. Stochastic welfare corrections lie
outside that comparison. Any multi-shock extension should recover these
impulse responses in the restricted case, flag indeterminacy and report
sensitivity to the 400-period terminal horizon.

### Heterogeneous-agent New Keynesian responses · CE5

**Extend** the [two-cohort model](../../src/qfe_infra/economics/hank.py)
for persistent income and asset dynamics. [Tests](../../tests/test_hank.py)
check one- and two-asset solutions, nonlinear perturbations, binding
constraints and six channels.
The 12-period response horizon does not lengthen a household's two-period
life. The [SCF calibration](../reference_models.md#an-empirical-income-profile)
supplies income dispersion only. For an extended quarterly US model, compare
[sequence-space derivatives](https://www.nber.org/papers/w26123) with nonlinear
transitions on matched grids. Check constraint switches separately and reserve
wealth or consumption moments for validation outside calibration.

### Household interest rate exposure · CE12

**Extend** the [rate exposure study](../../src/qfe_infra/economics/macro_finance.py).
[Fifteen synthetic paths](../../tests/test_macro_finance.py) verify zero-sum
transfers. Applying the reset scenario to [fixed survey holdings](../../src/qfe_infra/economics/survey_exposure.py)
gave mean net interest changes of [+117.37 or −133.93](../macro_finance.md#可选调查对照)
in 2025 dollars under two debt repricing assumptions. For US L2, reconcile
exposure by contract reset date when observable. Reproduce uncertainty for
group means with [replicate weights and multiple imputation](https://www.federalreserve.gov/econres/files/Standard_Error_Documentation.pdf).
Keep model-implied consumption separate from measured balance sheets.

### Corporate investment and financing · CE9

**Retain** the [eight-year deterministic owner problem](../../src/qfe_infra/economics/investment.py)
as an independent limit for dynamic financing. Irreversible investment and
an annual equity ceiling bind differently across the 12 synthetic firms.
[Tests](../../tests/test_investment.py) distinguish a local shadow value from
the discounted effect of moving a sequence of caps. Compare future stochastic
solvers against this optimum with shocks suppressed and debt disabled.
Match salvage timing and check that funding and complementary slackness
hold at every date.

## Equilibrium prices and trading

### Consumption claims and pricing kernels · CE7

**Validate** the empirical interpretation separately from [recursive pricing](../../src/qfe_infra/economics/equilibrium.py)
and [household clearing](../../src/qfe_infra/economics/exchange.py).
[Kernel tests](../../tests/test_kernels.py) exclude the held-out asset from
training. The [historical comparison](../equilibrium.md#ce7f--留出-euler-误差)
has four AMZN quarters, selected survivors, GDP as a consumption proxy and
a fixed price level. Use dated consumption and inflation, align real payoffs and
freeze kernel normalization. Compare held-out Euler moments and paired
uncertainty across a predeclared asset panel before ranking kernels.

### Portfolio flows and market clearing · CE10

**Validate** the [fixed-budget CES system](../../src/qfe_infra/economics/asset_demand.py)
before estimating flow effects from actual holdings. The two-fund experiment
reduces the heterogeneity in [Koijen and Yogo](https://www.nber.org/papers/w21749).
[Tests](../../tests/test_asset_demand.py) block known invalid and weak instruments.
The [11 synthetic equilibria](../asset_demand.md) cleared within 8.59e−13 relative
error. Exclusion is supplied by design. Stress correlated demand errors,
zero positions and issuer news. Report the range of price responses over
admissible elasticities and withhold a point multiplier under weak identification.

### Trading crowding · CE8

**Retain** the [deterministic mean field game](../../src/qfe_infra/economics/crowding.py)
as a price-taking limit. The quadratic objective assumes atomless traders
take aggregate speed as given. [Deviation tests](../../tests/test_crowding.py)
bound unilateral gains below 1e−12 USD on synthetic grids. A strategic
participant with material market share can change aggregate flow.
Compare the [finite-population game](../population.md) over decreasing trader
weights at fixed total inventory. Check convergence of both flows and
deviation gains, with and without common shocks.

### Adverse selection and auctions · Phase 14E and CE11

**Reference only** for [binary order learning](../../src/qfe_infra/economics/information.py)
and the [Gaussian call auction](../../src/qfe_infra/economics/liquidity.py).
[Enumeration and deviation tests](../../tests/test_liquidity.py) establish
conditional prices under known arrival and information laws. In the
[one-day TAQ sample](../taq_spreads.md), removing AA reversed the sign of the
trade-weighted five-minute realized spread. Check several days, trade-sign
rules and quote lags before generalizing that statistic. Inferring informed
participation requires an identified observation model.

## Estimation and validation

### Structural shock recovery · CE6

**Extend** [Gaussian measurement](../../src/qfe_infra/economics/measurement.py)
and [posterior integration](../../src/qfe_infra/economics/estimation.py) beyond
one innovation and fixed noise. [Dense conditioning](../../tests/test_measurement.py)
checks the filter. With a free noise scale, the [variance and first autocovariance](../empirical_validation.md)
give only two independent conditions for three unknowns.
Test identification with additional moments and compare recovery, interval
coverage and runtime as parameter dimension grows. The [New York Fed HANK study](https://www.newyorkfed.org/research/staff_reports/sr1071.html)
provides a sequential Monte Carlo comparison for larger models. Retain
quadrature as a small-system check.

### Inference from misclassified trades · CE13

**Reference only** for the [four-sign experiment](../../src/qfe_infra/economics/structural_inference.py).
The sign distribution depends on the informed share times one minus twice
the error rate. At 60% informed arrivals and 40% known error, changing priors moved interval coverage
from [500/500 to 0/500](../structural_inference.md). [Exact sampling checks](../../tests/test_structural_inference.py)
give a benchmark for future estimators. With unknown error, require the
reported identification set to contain observationally equivalent pairs.
At random classification it should contain every admissible share.

### Frozen GDP forecasts and decisions · CE14

**Extend** the [US GDP replay](../../src/qfe_infra/economics/reference_gdp.py)
by moving the [fixed sample window](../../src/qfe_infra/economics/study.py)
into the study specification. [Tests](../../tests/test_empirical_validation.py)
separate filtering from refitting. The [25 first-release comparisons](../empirical_validation.md)
after 16 training quarters show a −0.679 percentage point MAE difference
against AR(1), with a 95% interval spanning zero. CE6 already used these vintages.
On an independent window, require changing later revisions to
leave earlier predictions intact. Distinguish provider time from actual
local receipt and simulated utility from forecast accuracy.
