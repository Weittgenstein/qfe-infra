# Transfer from a reference economy to a user project

[S8 findings and decisions](../model_audit.md) · [Methods and examples](../models/integration.md)

The [fourth cycle](../validation.md#integrated-economic-research) already exercised
provider and business substitution. Reuse that evidence as a regression control.
A portable research method should let a separate project change the sample,
parameters and economic assumptions without editing the installed library.

### Which part of a structural model can I reuse?

**Extend** the Phase 35 / CE18 [solution entry point](../../src/qfe_infra/economics/reference.py#L170).
Only HANK accepts changed parameters there. The [GDP estimator](../../src/qfe_infra/economics/reference_gdp.py#L20)
accepts new observations within the CE14 design and imports its calendar, series
and prior grid. [Restoration tests](../../tests/test_reference_models.py) verify a
frozen prefix. Keep that experiment pinned. Require a second research calendar
and an alternative Aiyagari calibration to round-trip independently, reject an
incompatible solution and recompute clearing. Record the model period and the
first usable time of each fit.

### How does a change in demand reach a valuation?

**Validate** the transmission from [choice and production](../../src/qfe_infra/economics/transmission.py)
to [projected accounts](../../src/qfe_infra/corporate/operations.py).
[First-disclosure tests](../../tests/test_integrated_operations.py) separate
later amendments. The [household comparison](../research_evidence.md#where-did-the-structural-response-matter)
changed 3 of 210 order forecasts and no current deliveries or cash flow scores.
The [builder](../../examples/monetary_policy_to_execution/builders.py) supplies
the rate conversion, blending weights and delivery cap. Compare binding and
slack cases, then track backlog across periods before attributing a zero
response to household behavior. CE19–21 and Phase 36 leave these choices to the study.

### What is priced in and what can be predicted?

**Extend** Phase 37 [joint forecasts](../../src/qfe_infra/corporate/expectations.py).
One price yields a conditional margin set. The separate pooled predictor draws
dates exchangeably and preserves cross-asset residuals within each date.
[Maturity and score tests](../../tests/test_integrated_expectations.py)
verify arithmetic. Only 24 dates were common to the [eleven synthetic cases](../research_evidence.md#results-on-one-public-history).
Compare date blocks with independent draws under a known persistent process.
Fix the screen and draw count across specifications. Report tail calibration,
joint coverage and excluded dates before using scenarios for sizing.

### What survives funding and execution?

**Retain** Phase 38–42 as a transfer test. [Finite control](../../src/qfe_infra/investment/control.py)
permits [exhaustive comparison](../../tests/test_investment_control.py).
The [venue study](../../src/qfe_infra/investment/execution.py) gives partial
fills and immediate booking at receipt. The [external test](../../tests/test_flagship.py)
removes the generator. Both providers encode one history and the second
industry retains a quarterly clock and three stocks. For a new provider,
delay revisions and widen opening gaps separately. Require unchanged earlier
targets, changed feasible fills where expected and exact cash reconstruction.

### Can a second analyst reproduce a decision?

**Validate** LLM20–22 [research receipts](../../src/qfe_infra/integrated_research.py)
and [independent review](../../src/qfe_infra/integrated_mission.py).
The host fixes the admissible evidence before a bounded menu of choices.
[Grant tests](../../tests/test_integrated_mission.py) separate paper replay and
delayed scoring. The [script passed six cases per arm](../integrated_agents.md#what-passed-review).
Neither local model obtained approval. Pair valid model cards with late snapshots,
incompatible monetary units and unsupported policy claims. Score planner choices,
host vetoes and false rejections separately, with identical inputs and budgets.

## What a study must supply

Phase 34 [quantities](../../src/qfe_infra/integration.py) check declared units,
cutoffs and roles. [Tests](../../tests/test_integration_contracts.py) delay
filings and parameters together. The analyst still owns the transformation.
A fresh archive needs independent provenance and OS isolation for untrusted code.
The [policy example](../../examples/policy_to_portfolio/README.md) adds a
pricing kernel and an informative survey to CE12 impacts. Its six reconciled
accounts test a conditional mechanism. Keep the issuer study, this exercise
and the six equity allocation accounts separate when reporting results.
