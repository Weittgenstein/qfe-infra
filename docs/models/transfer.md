# Estimation, model risk and transfer

[Model index](../models.md) · [Research evidence](../research_evidence.md) · [Independent checks](../replication.md)

Use the question to choose an observable and a benchmark. The evidence
labels apply to a specific calculation. They convey no investment mandate.

### Does a new sample require a new fit?

**Controlled** changes of equilibrium parameters, release dates and
training windows exercise the [model lifecycle](../reference_models.md).
The [solver](../../src/qfe_infra/economics/reference.py) verifies the
equilibrium. The [GDP filter](../../src/qfe_infra/economics/reference_gdp.py)
checks the training prefix. Compare the [standalone project](../../examples/reference_transfer.py)
with the [calendar tests](../../tests/test_model_lifecycle.py) and
[receipts](../../tests/test_reference_transfer.py).

### Which parameters are identified?

**Synthetic** recovery and failure cases check [GMM, likelihood, simulated
moments and indirect inference](../../src/qfe_infra/econometrics/estimation.py).
Read the [inference guide](../professional_inference.md) before using
the [structural example](../../examples/structural_nk.py).
[Tests](../../tests/test_professional_inference.py) cover clustered scores,
boundary estimates and a weak instrument. A rank screen is local.

### Which household moments survive calibration?

**Historical** [SCF moments](../../src/qfe_infra/economics/us_survey.py)
supply targets for [conditional fits](../../src/qfe_infra/economics/us_households.py).
[Rebuild the survey](../../examples/us_survey.py), [change income persistence](../../examples/us_households.py)
and compare [untargeted moments](../heterogeneous_us.md). Check
[replicate weights](../../tests/test_calibration_inputs.py) and
[parameter sensitivity](../../tests/test_us_households.py).
[Stationary](../../src/qfe_infra/economics/heterogeneous.py) and
[finite-life](../../src/qfe_infra/economics/lifecycle.py) policies use
different distribution laws. The [synthetic example](../../examples/heterogeneous.py)
has independent [stationary](../../tests/test_heterogeneous.py) and
[age-profile](../../tests/test_lifecycle.py) controls.

### How does monetary news reach current spending?

**Synthetic** [transition paths](../../examples/distributional.py)
allow constrained households and an evolving distribution.
[Check](../../tests/test_distributional.py) the [equilibrium Jacobian](../../src/qfe_infra/economics/distributional.py)
against the [nonlinear economy](../heterogeneous_policy.md). The
[flagship intervention](../../examples/monetary_policy_to_execution/attribution.py)
uses the earlier household benchmark and [checks delivery timing](../../tests/test_flagship_attribution.py)
under the [original project assumptions](../flagship_attribution.md).

### Do structural forecasts beat autoregressions?

**Historical** comparisons use [quarterly GDP](../../src/qfe_infra/economics/us_macro.py)
and a [three-shock system](../../src/qfe_infra/economics/structural_nk.py).
[Generate the editions](../../examples/us_editions.py) and inspect the
[paired comparisons](../us_editions.md) and [prior sensitivity](../structural_nk.md).
Verify the [edition identity](../../tests/test_editions.py) and
[filter and smoother](../../tests/test_structural_nk.py).

### Do conditional prices explain industry returns?

**Historical** [US factor returns](../professional_pricing_factors.md)
enter [rolling regressions and SDF tests](../../src/qfe_infra/asset_pricing/conditional.py).
The [example](../../examples/conditional_pricing.py) includes a
measurement-error experiment. [Tests](../../tests/test_conditional_pricing.py)
separate snapshot revisions from predictive losses.

### Can a firm fund its operating plan?

**Historical** [first reports](../../src/qfe_infra/corporate/panel.py)
use a [fiscal calendar](../professional_issuers.md). [Refinancing](../../src/qfe_infra/corporate/refinancing.py)
uses synthetic cash flows. See the [example](../../examples/professional_issuers.py),
[amendment tests](../../tests/test_issuer_filings.py) and
[forecast and valuation tests](../../tests/test_professional_issuers.py).

### Who gains from substitution and access to credit?

**Synthetic** [heterogeneous demand](../../src/qfe_infra/economics/mixed_demand.py)
and [credit menus](../../src/qfe_infra/economics/finance_grid.py)
are separate experiments. Compare [market and finance cases](../../examples/professional_io.py),
[excluded instruments and grid sensitivity](../professional_io.md) and
[numerical controls](../../tests/test_professional_io.py).

### What can a price or hedge establish?

**Controlled** [option experiments](../../examples/professional_pricing.py)
compare [simulation](../../src/qfe_infra/derivatives/european.py),
[dated pricing](../../src/qfe_infra/derivatives/dated.py),
[smile interpolation](../../src/qfe_infra/derivatives/smile.py)
and [hedging](../../src/qfe_infra/derivatives/claims.py).
[Tests](../../tests/test_professional_pricing.py) include
[rare positive payoffs](../professional_pricing.md).

### How much risk can a funded policy take?

**Synthetic** [allocation experiments](../../examples/professional_portfolios.py)
pass [mean uncertainty](../../src/qfe_infra/risk/posterior.py) into a
[funding plan](../../src/qfe_infra/risk/funding.py).
A separate [adaptive policy](../../src/qfe_infra/control/income_grid.py)
responds to wealth. Compare [balance and optimality checks](../../tests/test_professional_portfolios.py)
with the [economic restrictions](../professional_portfolios.md).

### How much can be traded at the quoted cost?

**Controlled** [order schedules](../../src/qfe_infra/microstructure/execution.py)
and [fill identities](../../tests/test_professional_execution.py)
use simulated orders. The [example](../../examples/professional_execution.py)
also supports [partial historical tape data](../professional_execution.md)
for descriptive diagnostics.

### Can an analyst reject an unsupported inference?

**Controlled** [model selection](../../src/qfe_infra/model_catalog.py),
[estimation](../../src/qfe_infra/model_mission.py) and
[review](../../src/qfe_infra/model_mission_review.py) have separate checks
for [eligibility](../../tests/test_model_catalog.py), [recovery](../../tests/test_model_mission.py)
and [verdicts](../../tests/test_model_mission_review.py). Compare the
[local example](../../examples/model_missions.py) with [scripted controls](../model_missions.md).
