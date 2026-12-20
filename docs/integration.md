# From dated observations to investment decisions

A researcher must be able to explain why two numbers can enter the same
equation and when the result became available. The [economic contracts](../src/quant_engine/integration.py)
let an adapter declare units, frequency, stock or flow, population, price
basis and measure. For example, an annual mortgage rate in decimals and an
innovation in a model-period log rate require different declarations.
`Observation.read(expected)` rejects a mismatch. A study supplies the economic
mapping and its parameters. `derive` records the method, ordered input digests
and completion time. The method author remains responsible for the conversion.

## What reaches the analyst

The host normalizes each source into observed releases, estimates, filtered
latent states or explicit assumptions. The period end refers to the underlying
information, including for parameter estimates. Use the maximum of publication
and local availability as the earliest usable time. A forecast has a separate
target period. Never expose private simulated states as estimated inputs.

Pass only `observe(provider, as_of=cutoff)` to an analyst. It materializes
immutable versions and keeps no link to the provider. The latest published
eligible value is used per period, including an explicit withdrawal. With
`first=True` the first accessible release is locked, breaking simultaneous
arrivals by earliest publication. The digest covers the cutoff and all
eligible versions. A new observation can affect a later forecast without
rewriting earlier forecasts. A model parameter update follows the same rule.

This is an information boundary for cooperating code. For stronger isolation,
run the research process with access only to the exported public observations
up to its cutoff. Raw data, future outcomes, the simulator and its seed stay
with the host. The [contract tests](../tests/test_integration_contracts.py)
include a delayed filing and a parameter update at the same close. They also
check that projected statements cannot enter the legacy panel or database.

## Operating forecasts

[Phase 36](../src/quant_engine/corporate/operations.py) starts from a reported
balance sheet and an operating ledger in units and whole USD. A `Plan` describes
one fiscal quarter. Keep gross orders and cancellations separate. Subtract
deliveries from both orders on hand and available output. Revenue is recognized
on delivery. Pool opening inventory and current production at average cost
and round cost of sales to the nearest dollar, half up. Period overhead and
adjustment costs are expensed. The opening equipment balance limits depreciation.

Collect all old receivables and pay old suppliers. Ending trade credit comes
from current sales and production. Interest applies to opening principal.
Repay the short maturity, draw within the new credit limit and reclassify
the amount due next quarter. Tax positive profit, round tax and interest
to whole dollars using ties to even and assume no loss carryforward. Reject a
cash deficit rather than introduce an unreported loan. Recompute taxes without
interest for FCFF. FCFE includes net borrowing and precedes dividends.

Use `revise(info, opening, plan, target=..., method=...)` at each new information
event. The analyst constructs the plan from visible inputs and declared
assumptions. The result retains both the plan and the opening ledger. Its
projected account can seed another scenario period through `advance`. Only
observed openings can start a new forecast. `score` compares every vintage
with the first accessible quarterly operating cash flow. Report missing,
pending and scored observations separately. The [two-period example](../tests/test_integrated_operations.py)
checks direct cash receipts against the indirect method and includes an
amended disclosure. The example assumes one homogeneous inventory pool and
delivery accounting. A researcher must supply any other recognition rule.

## Market expectations and physical forecasts

[Phase 37](../src/quant_engine/corporate/expectations.py) reports a set of conditional
margins. Given enterprise value, base annual sales S, tax t, growth g,
incremental return R and annual WACC w, year j contributes
`margin × S × (1-t) × (1+g)^j × (1-g/R)` through year N. The investment in N
finances one more year of growth. Earnings are level thereafter, with no net
investment. Discount the perpetuity and solve for the margin for each combination.
N is the duration of growth. The model flags margins above one. Test a given
margin by searching the grid of growth, returns and discount rates. One price
does not identify a unique combination. [Tests](../tests/test_integrated_expectations.py)
check the equal growth and discount case, among others.

In a separate study, `predict` accepts dated cross-sections in fixed security
order. Features at the origin can include valuation ratios, forecast revisions,
factor exposures and operating signals. Only subsequent entry-to-exit labels
available at the current cutoff enter estimation. Each draw holds out a date
and resamples the other dates. Fit a standardized pooled ridge model or a
depth-three regression tree. Add the entire held-out residual vector, floored
at a total loss after adding the forecast. Combine equal numbers of draws per
method for the mixture. The resampling represents estimation risk and joint
residual risk under exchangeable dates. It does not address regime changes or
guarantee coverage. Use nonoverlapping windows and compare methods on the same
outcomes. A method named `tree` requires the ML extra.

`evaluate` returns marginal MAE, empirical interval coverage and continuous
ranked probability score (CRPS), plus expected shortfall of an equal-weight
portfolio in simple return units. The implementation uses order statistics.
A pairwise reference checks CRPS and a fractional tail is weighted exactly.
