# Corporate Finance, Fundamental Analysis & Industrial Organization

[Roadmap and status](roadmap.md#next-milestone) · [Architecture](architecture.md#corporate-finance-and-product-markets) · [Library choices](#library-choices)

Two firms can grow earnings at the same rate while
creating very different amounts of value. How much must each reinvest?
How long can it earn more on new investment than its cost of capital?
The third research cycle connects these questions to financial statements,
product competition and the prices of investor claims.

## Starting point in 0.2.0

| Available evidence | Limit |
| --- | --- |
| [Quarterly statements](fundamentals.md) and [SEC filing histories](expand_public.md) support dated ratios, including trailing operating cash flow less capital expenditure divided by sales. | This historical measure alone cannot establish future cash flow available to all investors or to common shareholders. The [ML dataset](../src/qfe_infra/ml/dataset.py) targets stock returns. |
| [CE9](investment.md) solves an eight-year investment problem under an equity financing limit. [CE10](asset_demand.md) uses its values in an asset demand experiment. | CE9 discounts net owner distributions at a fixed rate under a synthetic calibration. It has no debt or taxes. CE10 studies demand for securities. |
| [Firm margins](models/economics.md#firm-margins--phase-14d) track reported gross profit. [CE7](equilibrium.md) prices claims in model economies. | Accounting margins alone cannot identify marginal cost. Pricing a model dividend stream leaves the issuer's operating forecast open. |

## What you can run from a checkout

The 0.3.0 source includes the studies below. Start with the
[workflow commands](workflows.md#issuer-research) and record the source
revision. The [model index](models/issuers.md) links each example to its
implementation and tests.

| Question | Study | What the evidence supports |
| --- | --- | --- |
| Which amounts were knowable? | [Statements and returns](issuer_accounts.md) | Reconcile original and amended statements, isolate conflicting SEC facts and measure ROIC under two cash classifications. |
| How much cash can operations generate? | [Quarterly forecasts](issuer_forecast.md) | Compare four direct methods on archived first releases. A synthetic product market adds a fifth, linked forecast. |
| Who receives the cash? | [Valuation and financing](corporate_valuation.md) | Compare FCFF, FCFE, dividends and APV under matched policies. Audit transfers to owners and lenders. |
| What sustains a margin? | [Product markets](product_market.md) and [dynamic financing](dynamic_firm.md) | Trace costs into prices and operating profit. Study investment and liquidation when credit depends on expected recovery. |
| Which states make a payment valuable? | [Production pricing](production_pricing.md) | Recover state prices from consumption and replicate a held-out claim. Check a constant discount rate in the deterministic case. |
| Can an analyst support a claim? | [Issuer mission](issuer_mission.md) | Compare scripted and local model decisions against a dated journal and an independent valuation. |

The archived exercise stops at quarterly operating cash flow. It lacks
dated product inputs, marginal financing costs and target leverage for
a listed-company DCF. The structural models and valuation checks use
declared synthetic assumptions. Their numerical results belong to
different economies and units.

## Phase 29A acceptance

Start with a synthetic nonfinancial issuer reporting in whole US dollars.
At the opening date it has cash of 20, net property, plant and equipment
of 80, liabilities of 40 and equity of 60. It collects 50 in sales, pays
30 in operating costs, records depreciation of 5, buys equipment for 10
and pays a dividend of 2. Assume no other transactions, taxes or interest.
An amendment reclassifies 2 of the cash costs as equipment purchases.
Depreciation starts next period for the new equipment.

The following hand calculation defines the expected outputs.

| Quantity | Original filing | Amended filing |
| --- | ---: | ---: |
| Net income | 15 | 17 |
| Cash from operations | 20 | 22 |
| Cash from investing | −10 | −12 |
| Cash from financing | −2 | −2 |
| Closing cash | 28 | 28 |
| Closing net equipment | 85 | 87 |
| Closing liabilities | 40 | 40 |
| Closing equity | 73 | 75 |
| Closing assets | 113 | 115 |

Rebuild the statements independently from the transactions. Check the cash
roll-forward, the movement in retained earnings and the balance sheet.
Preserve the [positive capital expenditure convention](fundamentals.md)
when mapping the investing outflow. Both versions end with the same cash.
Mixing the original income statement and amended balance sheet must fail
even if each statement balances on its own.

Give the amendment a later availability time than its publication time.
Before it becomes available, reproduce the original snapshot including
its source identifiers. Apply the amendment only at an eligible cutoff.
Keep an omitted item distinct from a reported zero. Corrupt one amount
by one dollar and identify the failed identity.

### Does the reclassification change value?

Suppose the issuer sells one composite unit every quarter. Sales and
expensed cash costs stay at the latest disclosed levels. Replacement
spending equals depreciation, and the firm needs no working capital.
There are no taxes or interest payments. Value the resulting level stream
at an assumed 2% per quarter. Treat cash as excess and debt as callable at
par. The first payment comes one model quarter after the valuation date.

This example uses the base installation from the same source tree.

```python
from math import isclose

from qfe_infra.corporate.accounting import benchmark, snapshot
from qfe_infra.corporate.projection import Drivers, project
from qfe_infra.corporate.valuation import dcf, equity_value, growing_perpetuity

for cutoff in ("2024-05-10T12:00Z", "2024-05-13T16:00Z"):
    _, row = snapshot(benchmark(), cutoff)
    drivers = Drivers(price=row.revenue, volume=1, unit_cost=row.cash_costs,
                      overhead=0, working_capital=0, depreciation=5,
                      capex=5, dividend=0, tax_rate=0)
    path = project(row, [drivers] * 4)
    flows = [q.operating_cash_flow - q.capex for q in path]
    terminal = growing_perpetuity(flows[-1], rate=.02, growth=0)
    operations = dcf(flows, .02, terminal_value=terminal)
    equity = equity_value(operations, debt=row.long_debt, nonoperating_assets=row.cash)
    assert isclose(operations, flows[0] / .02)
    print(row.filing_id, flows[0], round(equity, 2))
```

The original filing gives quarterly free cash flow of 15 and common
equity of 738. The amendment gives 17 and 838. Both filings show the
same historical cash flow after capex of 10. The valuation difference
comes entirely from assuming the two dollars of lower cash costs persist
while future capex stays fixed. If the reclassified spending recurs as
additional maintenance investment, those two dollars remain a cash use
and the valuation gain disappears. The [issuer mission](issuer_mission.md)
tests whether the analyst can support the specified replacement scenario.

## From disclosures to investor claims

The following checks explain how to interpret the [reference studies](research_evidence.md#issuer-cash-flows-and-claim-prices).

**Phase 29B and Phase 30.** Reuse the [local SEC archives](expand_public.md)
first. Preserve issuer, accession, concept, context, units, fiscal calendar
and clocks. Distinguish point-in-time balances from period flows. Derive a
quarter from cumulative amounts only when both are available and comparable.
Use the later availability time. Check against direct disclosures where
possible and retain conflicts.
The existing audit records an AMZN cash flow discrepancy and competing XOM
revenue tags. Report coverage as of each cutoff. Selecting firms by year-end
completeness would leak future information. Separate operating assets and
liabilities from financing before computing returns on invested capital.

**Phase 31.** Forecast single-quarter results one and four fiscal quarters ahead.
Compare direct operating cash flow forecasts with projections built from
prices, volumes, margins, working capital and investment. Start with the
same quarter last year. Fit only on targets already disclosed at each
forecast origin. Score on common first releases and report exclusions,
signed errors, absolute errors and interval coverage by horizon. Evaluate
restatements separately. Future macro inputs supplied by an analyst define
a scenario. See [CFA Institute on financial forecasting](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/company-analysis-forecasting).

**Phases 32 and 33.** For a simplified nonfinancial firm, subtract net
capital expenditure and the increase in operating working capital from
after-tax operating profit to obtain free cash flow to the firm (FCFF).
Match FCFF to the weighted average cost of capital (WACC) under a stated
target leverage policy. Match free cash flow to equity (FCFE) to the cost
of equity. For a CAPM baseline, date the risk-free rate, equity beta and
market risk premium. Document the borrowing rate, tax treatment and target
market value weights. For adjusted present value, price financing effects separately
and count each tax shield once. Align currency, inflation, timing and risk.
Bridge operations to common equity using nonoperating assets, debt and
other claims. Account for dilution explicitly. See the [CFA valuation
guide](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/free-cash-flow-valuation)
and [MIT's financing examples](https://ocw.mit.edu/courses/15-402-finance-theory-ii-spring-2003/51227cf624ebb0b4043c743d84e1335d_lec14awaccapv.pdf).

### A valuation check that links growth to competition

Suppose next year's after-tax operating profit is 100, WACC is 8% and
perpetual growth is 3%. Assume all growth comes from reinvestment at a
constant return on new invested capital (RONIC). Following [Damodaran's
stable growth calculation](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/valquestions/termvalueexreturns.htm),
the reinvestment rate is growth divided by RONIC. Divide next year's
FCFF by WACC less growth, requiring WACC to exceed growth.

| RONIC | Reinvestment | FCFF | Value of operations |
| ---: | ---: | ---: | ---: |
| 12% | 25 | 75 | 1,500 |
| 8% | 37.5 | 62.5 | 1,250 |
| 6% | 50 | 50 | 1,000 |

With zero growth and no net reinvestment the same business is worth 1,250.
The middle case must reproduce that value. These are arithmetic benchmarks.
The economic question is how entry, substitution and rival investment
change the duration of excess returns.

## Structural and agent studies

- **CE15.** Start with a single-product demand curve with a known elasticity.
  Extend to [differentiated products](https://www.nber.org/papers/w4264).
  Declare market boundaries, outside shares, prices, ownership, instruments
  and conduct. Check derivatives and price responses to a cost shock.
  Withhold structural conclusions if the instruments fail. In a separate
  [entry and exit](https://doi.org/10.2307/2297841) exercise, give the firm
  one chance to enter. Check that the break-even entry cost equals the
  present value of a known profit stream.
- **CE16 and CE17.** Solve for investment and financing under productivity
  risk. To recover CE9, fix productivity, rule out borrowing, default,
  taxes and cash retention, and match its technology, equity limits,
  discount factor, payment dates and terminal liquidation. Link
  household consumption to a stochastic discount factor and value the same
  dated payments by state. Verify the risk-free bond, firm budgets, optimality
  and market clearing. Compare with a constant WACC only where risks and
  financing assumptions coincide.
- **LLM19.** Give the analyst a cutoff and a bounded set of filings.
  Require citations, explicit assumptions, a counterargument and conditions
  that would overturn the valuation. An independent evaluator reconstructs
  the statements and arithmetic. Test a late filing, an unsupported claim
  and a restart without duplicate work. Keep [research, holdout access and
  paper orders](llm_agents.md) separately authorized. A market price alone
  cannot validate an intrinsic value estimate.

## Library choices

The [forecast](issuer_forecast.md) uses statsmodels and scikit-learn.
[Product demand](product_market.md) uses the existing IV estimator and
checks the estimate with a within-product calculation. Two optional
comparisons ran with numpy-financial 1.0.0 and PyBLP 1.3.0. Neither is
required in the base installation. The remaining specialist libraries
below are candidates. The [validation record](validation.md#issuer-research)
separates integrations from independent checks.

| Task | Public interface or reference | Independent check and limits |
| --- | --- | --- |
| Filing validation | Keep the [Company Facts adapter](../src/qfe_infra/datasets/providers/sec.py). Evaluate [Arelle's Python API](https://arelle.readthedocs.io/en/latest/python_api/python_api.html) for original XBRL filings. | [SEC aggregates](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) cover standard concepts for the whole entity. For extensions or segments, use the filing and pinned local taxonomies. Run one active Arelle session per process. Match reported facts to the filing and check the accounting identities separately. |
| Forecasting | Reuse [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html), [linearmodels](https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.PanelOLS.html) and [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html). | Compare with a seasonal forecast and a small manual refit. QFE Infra selects mature targets and filing vintages. Future time effects and realized future regressors are unavailable at the origin. |
| Valuation | Use [numpy-financial](https://numpy.org/numpy-financial/latest/npv.html) for equal-period NPV checks. Candidates include [FinanceToolkit](https://github.com/JerBouma/FinanceToolkit/blob/main/financetoolkit/models/wacc_model.py) for accounting proxies and [QuantLib](https://quantlib-python-docs.readthedocs.io/en/latest/termstructures/yield.html) for dated debt payments. | Check the time-zero convention against a hand sum. Report how book debt, historical interest expense and effective tax rates differ from market weights, marginal funding costs and usable tax shields. A yield curve alone cannot price operating risk. |
| Product markets | Use [PyBLP](https://pyblp.readthedocs.io/en/stable/background.html) for demand estimation, multiproduct Bertrand pricing and counterfactuals. | Recover known elasticities and check first-order conditions independently. Convert [population-normalized profits](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_profits.html) to issuer totals by market size, ownership and period before accounting for fixed costs, taxes and reinvestment. |
| Dynamic firms | Consider comparing a small [QuantEcon.jl](https://quantecon.github.io/QuantEcon.jl/stable/api/QuantEcon.html) discrete dynamic program with a constrained formulation in [JuMP](https://jump.dev/JuMP.jl/stable/) where applicable. | Specify the solver separately. Check a small case by enumeration, then measure policy errors under grid refinement and reproduce CE9's financing shadow values. |

Evaluate [Arelle](https://github.com/Arelle/Arelle/blob/master/LICENSE.md)
(Apache-2.0) when a filing requires document-level validation, and review
[PyBLP](https://github.com/jeffgortmaker/pyblp) (MIT) for additional demand models. For the Julia benchmarks, review
[QuantEcon.jl](https://github.com/QuantEcon/QuantEcon.jl) (BSD-3-Clause)
and [JuMP](https://jump.dev/JuMP.jl/stable/) (MPL-2.0) separately from
the solver. Plugins, taxonomies and data have their own terms.

Before adoption, follow the [library reuse policy](architecture.md#library-reuse).
Record the upstream version, license, solver or plugin versions, offline
inputs, numerical tolerances, failures and cost of installation. Cite the
method and implementation separately. Keep user filings and fitted models
outside the distribution.
