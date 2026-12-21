# Issuers and product markets

[S8 audit](../model_audit.md) · [Model index and reproduction guides](../models/issuers.md)

A balanced journal is a useful control even for a single synthetic firm.
Estimating the firm's financing costs, forecasting its operating cash flows
and inferring its market power each require additional evidence. The
[recorded results](../validation.md) below describe the existing cases.
The proposed checks leave issuer selection, product definitions and
investment assumptions with the research project.

## Accounts and forecasts

### Three statements and operating returns

**Extend** the [filing importer](../../src/qfe_infra/corporate/filings.py)
to replay a collection of user-supplied fiscal calendars and accession
receipt times. A single-calendar import already accepts receipt times by
accession. Publication is set to the start of the next New York day after
filing. The [historical study](../issuer_accounts.md#historical-coverage)
applies this approximation to five issuers. Of 300 annual flow checks, 110 lacked inputs,
and just 19 quarters supported industrial ROIC. Add a second 53-week issuer
to the [quarterly tests](../../tests/test_issuer_filings.py). Rebuild flows
independently and require a late amendment to leave earlier
[operating ratios](../../tests/test_issuer_analysis.py) unchanged.

### Direct and linked cash flow forecasts

**Extend** the [forecast comparison](../../src/qfe_infra/corporate/forecast.py)
to report paired loss uncertainty by horizon and issuer. [Refit tests](../../tests/test_issuer_forecast.py)
check first releases. Six mature labels permit fitting, yet just 25 one-quarter
and seven four-quarter [historical targets](../issuer_forecast.md#reference-runs)
survived across three issuers. The [linked projection](../../src/qfe_infra/corporate/projection.py)
used synthetic product plans. Freeze a broader panel with dated plans,
delay a subset, and verify exclusions and interval coverage against a
hand-built calendar before comparing errors with seasonal forecasts.

## Corporate decisions and valuation

### Cost of capital and investor claims

**Retain** the [annual valuation model](../../src/qfe_infra/corporate/valuation.py)
for target leverage reset each year, usable interest deductions and specified
discount rates. [Direct sums](../../tests/test_corporate_valuation.py)
check claims. In 432 synthetic cases the largest adjusted present value
discrepancy was below USD 9.6e−12. Estimating issuer risk premia remains
separate. Stress [terminal growth](../corporate_valuation.md) toward the
discount rate from below, verify relative errors against high-precision
payment sums and reject divergent perpetuities.

### Capital structure and payout

**Retain** the [financing ledger](../../src/qfe_infra/corporate/policy.py)
for attribution with fixed investment and serviceable debt. Interest deductions
expire when unused. [Claimant checks](../../tests/test_corporate_policy.py)
and an independent decimal ledger reconciled seven synthetic cases within
USD 2.1e−14. Default and refinancing risk need additional assumptions.
Shift operating income across the interest deduction threshold. For each
path, compare [equity NPV](../corporate_valuation.md#auditing-transfers) with
its all-equity counterpart at the same tax rate. Require the difference to
equal discounted interest tax shields less the issuance fee. Check zero
lender NPV for debt issued at par.

## Structural models

### Pricing power and entry

**Integrate** an optional heterogeneous demand estimator for
[differentiated products](https://www.nber.org/papers/w4264). The
[homogeneous logit](../../src/qfe_infra/economics/product_market.py)
recovers synthetic price sensitivity of 1.25 with a valid excluded cost
shift. [Tests](../../tests/test_product_market.py) cover ownership and entry.
The [PyBLP comparison](../product_market.md) checks the price coefficient,
costs and profits. Require recovery of logit shares and markups at zero
taste dispersion, then test substitution across close products. Instrument
validity and market boundaries still need case-specific justification.

### Financing constraints and default

**Extend** [dynamic firm](../../src/qfe_infra/economics/dynamic_firm.py)
convergence checks to cash and debt. Lenders price recovery using the
borrower's continuation policy. [Small-grid tests](../../tests/test_dynamic_firm.py)
check policy choices. Refining capital from 320 to 640 intervals moved
[initial value](../dynamic_firm.md) by 0.001671 with fixed financial grids.
Refine each grid separately and jointly, comparing loan prices and default
boundaries under several recovery assumptions. A stable initial value can
coexist with unstable borrowing decisions near default.

### Household demand and production

**Reference only** for the [complete-market economy](../../src/qfe_infra/economics/production_pricing.py).
Specified preferences and technologies determine consumption and state
prices. [Replication tests](../../tests/test_production_pricing.py)
cover a contingent claim with stock and bonds. Synthetic clearing and
replication errors were below 1e−12. The [constant-rate check](../production_pricing.md#when-a-constant-rate-works)
assumes flat deterministic consumption. Remove a spanning security and
require the replication check to flag an unattainable payoff even when
the preference model still supplies a price.

## Issuer research

### Bounded fundamental analysis

**Validate** the [four-decision exercise](../../src/qfe_infra/issuer_mission.py)
on unseen cases. [Independent review](../../src/qfe_infra/corporate/research.py)
recomputes postings and value. [Fault tests](../../tests/test_issuer_mission.py)
check unsupported reports. In two [local repetitions](../issuer_mission.md#local-results)
the script passed six of six synthetic tasks each time. Neither local model
secured approval for any of the six reports. Vary amendment timing and withhold a required input.
Measure false acceptance and rejection on independently labeled reports
separately from the analyst's ability to reach a supported decision.
