# Issuers and product markets

[Model index](../models.md) · [Research guide](../corporate_finance.md) · [Evidence](../research_evidence.md#issuer-cash-flows-and-claim-prices)

## Accounts and forecasts

### Three statements and operating returns

**Historical and synthetic.** Start with the [USD journal](../../src/qfe_infra/corporate/accounting.py).
An amendment reallocates operating spending to equipment. Verify that
[disclosed facts](../../src/qfe_infra/corporate/filings.py) and
[operating capital](../../src/qfe_infra/corporate/analysis.py) move
only at their availability dates. Run the [accounts study](../../examples/issuer_accounts.py).
Check [postings](../../tests/test_issuer_accounts.py), [quarterly flows](../../tests/test_issuer_filings.py)
and [ratio denominators](../../tests/test_issuer_analysis.py).
[Historical coverage](../issuer_accounts.md#historical-coverage) varies by field.

### Direct and linked cash flow forecasts

**Historical and synthetic.** [First releases](../../src/qfe_infra/corporate/forecast.py)
determine which labels can enter each refit. [Pro forma statements](../../src/qfe_infra/corporate/projection.py)
map prices and quantities into taxes, working capital, capex and cash.
The [example](../../examples/issuer_forecast.py) and [tests](../../tests/test_issuer_forecast.py)
compare forecasts on common dates. The [product scenario](../issuer_forecast.md)
has information unavailable in the historical filings.

## Corporate decisions and valuation

### Cost of capital and investor claims

**Synthetic.** [Discounting](../../src/qfe_infra/corporate/valuation.py)
under annual leverage resets links operating cash flows to equity, dividends
and tax shields. Compare the [study](../../examples/corporate_valuation.py)
with [direct payment sums](../../tests/test_corporate_valuation.py).
[Terminal assumptions](../corporate_valuation.md) govern how much growth costs.

### Capital structure and payout

**Synthetic.** [Project ledgers](../../src/qfe_infra/corporate/policy.py)
assign borrowing, tax, fees and distributions to claimants. The
[example](../../examples/corporate_policy.py) holds investment fixed.
[Tests](../../tests/test_corporate_policy.py) reconcile shareholder wealth
and independently check [creditor transfers](../corporate_valuation.md#auditing-transfers).

## Structural models

### Pricing power and entry

**Synthetic.** [Product demand](../../src/qfe_infra/economics/product_market.py)
uses an excluded cost shift. Run the [pricing example](../../examples/product_market.py)
and [test](../../tests/test_product_market.py) ownership, pass-through and
entry thresholds. The [identification checks](../product_market.md)
depend on an explicit exclusion assumption.

### Financing constraints and default

**Synthetic.** [Dynamic firms](../../src/qfe_infra/economics/dynamic_firm.py)
choose investment, debt, cash and exit. The [study](../../examples/dynamic_firm.py)
prices credit using the borrower's continuation policy.
[Tests](../../tests/test_dynamic_firm.py) cover [seniority, grid refinement](../dynamic_firm.md)
and recovery of the earlier equity-financed benchmark.

### Household demand and production

**Synthetic.** In a [production economy](../../src/qfe_infra/economics/production_pricing.py),
state prices depend on consumption. The [study](../../examples/production_pricing.py)
prices an unused contingent payoff. [Replication tests](../../tests/test_production_pricing.py)
use stock and bonds. [Constant-rate discounting](../production_pricing.md#when-a-constant-rate-works)
has a matched deterministic control.

## Issuer research

### Bounded fundamental analysis

**Controlled synthetic tasks.** The [host](../../src/qfe_infra/issuer_mission.py)
limits each analyst to four decisions. [Independent review](../../src/qfe_infra/corporate/research.py)
checks the journal and recomputes the value. Run the [comparison](../../examples/issuer_mission.py)
and [fault tests](../../tests/test_issuer_mission.py). Read the [evaluation](../issuer_mission.md)
before interpreting local model scores.
