# Fiscal calendars, issuer forecasts and refinancing

Phase 47 asks two questions. Can a researcher pool the information
available across companies to forecast cash needs? How much does
refinancing change shareholder value under specified funding terms?
The archived and synthetic studies answer different parts of the problem.

## Reproduce

Use a checkout with the econometrics and ML extras. The first command
prices a synthetic financing plan. The second reads the same five US
Company Facts archives as the [earlier issuer study](issuer_accounts.md#historical-coverage).
Both commands run offline and print a new summary path.

```bash
.venv/bin/python examples/professional_issuers.py
.venv/bin/python examples/professional_issuers.py --archive market_data --as-of 2026-12-16T00:00Z
```

## Dated company histories

A project supplies one [IssuerSource](../src/qfe_infra/corporate/panel.py)
per legal entity. Specify the symbol, CIK, local archive directory,
a contiguous sequence of `FiscalYear` calendars with four actual quarter
ends per year and, if available, a receipt timestamp per accession.
For a week-based calendar, `fiscal_weeks(2023, end, extra=1)` allocates
the 53rd week to the first quarter. Omit `extra` for a 52-week year.

`disclosures(sources, clock="receipts")` enforces a publication floor at
the start of the next New York day after filing and waits for each receipt.
Treat filings published on the same day as one batch. To derive a discrete
flow from cumulative amounts, use the latest comparable version of the
preceding fiscal quarter published through that day, including a same-day
amendment. If the filing directly reports the discrete amount,
check it against the difference when available and withhold conflicts.
The resulting account becomes visible at the latest of the publication
floor and the receipt times of all filings used. Later publications cannot
rewrite the derivation. Two versions of the same fiscal quarter published
on the same day are ambiguous and fail admission. Accession identifiers
cannot establish their order. Use `clock="local"` to wait for the whole
archive or `clock="filing_day"` for the historical approximation.
The [SEC's API description](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
explains the entity-wide, standardized concepts in this feed. Extensions,
segments, real-time acceptance timestamps and historic vendor snapshots
need separate sources. The [tests](../tests/test_professional_issuers.py)
exercise two issuers with different extra weeks and delayed receipts.

The [example](../examples/professional_issuers.py) covers FY2010–25 and
322 filing versions. It uses the filing-day assumption. Of 960 annual
flow checks across AAPL, AMZN, JPM, MSFT and XOM, 451 matched exactly,
508 lacked inputs and one failed. The only batch spanning two fiscal
quarters contained JPM's FY2012 Q1 amendment and Q2 report. The Q2
filing reported net income of USD 4,960 million, consistent with cumulative
income of 9,884 million less amended Q1 income of 4,924 million. The
original Q1 amount was 5,383 million. Matching the amendment also resolved
four annual checks for operating, investing and financing cash flows and
dividends.

The archived AAPL FY2013 quarterly
dividend amounts summed to USD 10,552 million. The
[annual filing](https://www.sec.gov/Archives/edgar/data/320193/000119312513416534/d590790d10k.htm)
reports USD 10,528 million. Its first two quarters show 2,486 and 2,490
million while the original quarterly inputs imply 2,500 million each.
The 24 million residual remains in the audit. We do not revise earlier
quarterly histories using the annual breakdown. None of the three
forecasts below uses that field.

## A pooled forecast with first observable labels

Use `forecast_panel(accounts, as_of=..., issuers=...)` with a declared
set of comparable firms. This study excludes JPM from operating forecasts
because it is a bank. At a common release timestamp process all first
observable labels before fitting. Amendments can update subsequent
predictors. A missing value on the first release remains unscored.
A newly delivered old quarter cannot originate a forecast when a more
recent quarter is already known. Scores exclude origins that reached
or passed the end of their target period before the forecast was issued.

For each field and horizon h in {1, 4}, predict the single quarter q+h.
The seasonal forecast S is the observed amount at q+h−4. Fit a ridge
regression to the change from S divided by total assets A at origin q.
Use S/A, the current amount divided by A and the year-over-year difference
divided by A. Fit the standardizer on matured training records only.
The expanding fit uses a common intercept, penalty 8 and a minimum of
12 training records, pooling issuers with equal weight per record.
The test suite independently reconstructs the centered ridge normal
equations. Add the fitted change times A to S, flooring predicted capex
at zero. Operating working capital is current assets less cash and
current liabilities plus short-term debt. Missing debt is unknown.
These forecasts do not impose a joint balance-sheet identity. Use the
[linked projection](issuer_forecast.md#linked-statements-and-competition)
when the study supplies an operating plan.

The original [sales-based comparison](issuer_forecast.md#reference-runs)
produced 60 one-quarter and 38 four-quarter matches over this wider
five-issuer sample, up from 25 and seven in FY2020–24. Recovering JPM's
Q2 cash flow added six matches at each horizon in that comparison.
The four-company pooled study below excludes JPM, so its input digest
and all paired scores were unchanged. The new design also changes
the predictors, training population and scale. Its larger coverage
cannot establish a gain relative to the old method.

| Target | Quarters ahead | Matches | Seasonal MAE | Pooled MAE | Paired difference, 95% interval | Interval coverage |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Operating cash flow | 1 | 147 | 127.47 | 108.54 | −18.93 [−38.33, +1.18] | 118/131 |
| Operating cash flow | 4 | 118 | 146.40 | 131.11 | −15.28 [−31.41, −0.43] | 74/91 |
| Capex | 1 | 153 | 34.25 | 28.56 | −5.69 [−9.71, −1.58] | 110/137 |
| Capex | 4 | 140 | 39.99 | 49.18 | +9.18 [−0.74, +22.02] | 100/114 |
| Operating working capital | 1 | 92 | 194.63 | 119.69 | −74.94 [−117.61, −40.44] | 69/80 |
| Operating working capital | 4 | 79 | 194.86 | 228.15 | +33.29 [−24.50, +93.70] | 49/59 |

Losses are absolute errors in basis points of origin assets. The
difference is pooled less seasonal on common issuer-quarters.
The summary also reports per-issuer results and exclusion counts.
For the paired intervals draw four-quarter circular blocks of calendar
quarters, jointly across issuers, including empty dates (999 replicates,
seed 4701). Require eight observed calendar quarters for an interval.
This conditions on the forecast paths. Multiple comparisons, changes
in coverage and selection of surviving issuers limit inference.

The last column evaluates a separate nominal 80% forecast interval.
Use the absolute asset-scaled errors already observed for that issuer,
field and horizon. For n such errors take order statistic ceil(0.8(n+1))
when available and multiply by current assets for the USD half-width.
Serial dependence and rolling changes in the estimation sample preclude
a general coverage guarantee.

## Funding commitments and adjusted present value

The synthetic [refinancing example](../src/qfe_infra/corporate/refinancing.py)
uses 120 monthly observations of an unlevered asset proxy. Its OLS beta
is 1.12987 with a three-lag HAC covariance. A 3% annual cash rate and
an assumed 5% annual market premium imply an 8.649% asset discount rate.
Its approximate 95% band of 8.261% to 9.038% conditions on both rates
and the proxy choice. An equity return series would require an explicit
leverage adjustment.

For annual end-of-period FCFF, value operations independently of debt.
At the horizon, stable FCFF equals next NOPAT times (1 − growth / RONIC).
Require growth below the discount rate and reinvestment at most one.
Following the [adjusted present value decomposition](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/valquestions/apv.htm),
add usable interest tax shields and subtract issuance fees. This model
assumes deterministic financing terms, no default and a fully committed
equity backstop. It discounts these financing flows along the stipulated
debt curve. Interest deductions expire above taxable earnings.

Each `Draw` issues a par bullet after debt service in its issue year.
For discounts D, issue year a and maturity b, the annual coupon rate is
(D[a] − D[b]) divided by the sum of D[a+1] through D[b]. Every loan
matures by the terminal date. The report checks aggregate lender NPV
against zero and independently reconstructs owner value from the
schedule. Reported equity deducts the opening face and includes opening
fees. Subsequent negative payouts are required cash contributions.

With USD 180 due in year two, the largest equity call is USD 123.53.
Rolling USD 120 to year five reduces it to USD 40.45. Equity rises
from USD 975.06 to USD 977.68 under the same operating path.
Holding next NOPAT and RONIC fixed, the rollover case supports the
original equity value at 2.969% perpetual growth instead of 3%.
This reverse calculation requires positive next earnings and a return
on incremental capital above a positive discount rate. The same prices
can imply other growth rates under different financing or risk inputs.
