# Issuer statements and financial analysis

Run the offline example from a source checkout. The base installation is sufficient.

```bash
.venv/bin/python -m examples.issuer_accounts
```

## Three statements from one journal

The [hand calculation](corporate_finance.md#phase-29a-acceptance) supplies
independent targets for the [journal tests](../tests/test_issuer_accounts.py).
The synthetic issuer starts with USD 60 of contributed capital, zero retained
earnings and USD 40 of long-term debt. Its only current asset is cash.
Depreciation applies to opening equipment. A dividend is declared and paid in
the quarter. The amendment moves USD 2 from operating costs to equipment,
increasing net income and operating cash flow by USD 2. Closing cash stays
at USD 28 and retained earnings move from USD 13 to USD 15.

```python
from qfe_infra.corporate.accounting import benchmark, snapshot, require_balanced

versions = benchmark()
opening, quarter = snapshot(versions, "2024-05-10T12:00Z")
require_balanced(quarter, opening)
print(quarter.filing_id, quarter.net_income, quarter.capex)  # Q1 15.0 10.0
```

[Account](../src/qfe_infra/corporate/accounting.py) extends the
[USD quarterly statement](fundamentals.md) with optional closing balances
and quarterly flows. Capital expenditure is a positive use of funds. Changes
in cash, net investing and financing flows and adjustments are signed.
`reconcile` returns each identity's residual in dollars. Missing terms give
`None`. Only a computed zero is evidence for an identity. `require_balanced`
rejects any nonzero residual. A matching balance sheet alone would miss
the change to net income. The retained earnings check also needs dividends
declared and any other signed changes to retained earnings.

`snapshot` works on both statement types. The cutoff includes its timestamp.
It selects the latest publication available for each issuer and fiscal
quarter, replacing the whole earlier version. The amendment was published
on May 10 and became usable on May 13 at 16:00 UTC. The report contains
both cutoffs, filing IDs, statement digests, amounts and residuals. For trading,
still apply the [next-session rule](fundamentals.md#按交易日还原).

## From Company Facts to single quarters

Use the [existing local archives](expand_public.md) for AAPL, AMZN, JPM,
MSFT and XOM. The command never downloads data. Repeat `--as-of` to select
other UTC cutoffs. With two cutoffs the output includes the union of the
two snapshots. Use the accession list under each cutoff to reproduce that
view. Run with one cutoff if the recipient may only see that vintage.

```bash
.venv/bin/python -m examples.issuer_accounts --sec-root market_data
```

[The adapter](../src/qfe_infra/corporate/filings.py) checks each archive
digest, request and issuer CIK. `collect()` returns disclosures with source
records. `history()` returns just the account versions. The example writes
`filings.json` and its digest alongside the summary. The detailed file
retains the US GAAP concepts, USD amounts, accession, fiscal calendar,
instant or duration, optional frame, filing day and archive receipt time.
[Company Facts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
covers standard concepts applying to the whole entity. The archive does
not supply the original XBRL context IDs, extensions or segment facts.
No document-level XBRL validation was performed.

The sample covers FY2020–24. Apple's first quarter of FY2023 has 14 weeks.
Microsoft closes in June. A filing becomes public at the start of the
following New York day under the [existing convention](expand_public.md).
This approximates historical public availability. Local archive receipt
was later. `fiscal_disclosures(..., local=True)` also requires that receipt.
Alternatively, pass an accession-to-timestamp mapping as `available`.

- Match the issuer's fiscal year and period, quarter end, filing type and
  USD unit. Keep exact integer dollars. A closing balance has no start date.
- For a discrete quarter use the disclosed amount or subtract the preceding
  year-to-date amount from the current one. Both cumulative figures must
  have the same concept and fiscal start. Freeze the latest prior disclosure
  published before the current filing. Require both inputs to be available
  before exposing the complete checked version. An amendment never edits
  the original derivation.
- Compare direct and derived values where both exist. Set a conflicting
  field to missing and keep both sources. Other fields and earlier quarters
  remain eligible. Compare the four visible flows with the annual total,
  flagging discrepancies after amendments. A residual quarter makes the
  annual check partly mechanical.

### Historical coverage

| UTC cutoff | Quarters | Revenue | Net income | CFO | CapEx | Matched annual flows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023-07-02 00:00 | 68 | 43 | 68 | 67 | 42 | 113 of 180 |
| 2025-03-31 23:59:59 | 100 | 67 | 100 | 99 | 60 | 190 of 300 |

Annual coverage spans twelve mapped flows for each visible year-end filing.
The remaining 110 final comparisons lacked inputs. All 80 available balance
sheets reconciled, using consolidated equity where reported. The change
in cash including restricted cash matched opening and closing balances
in 95 quarters. A full roll-forward from cash flow components and currency
effects was possible in 39 quarters. All 39 matched. Other changes in
retained earnings were unavailable, so the historical retained earnings
identity remains untested.

The final sample isolated 13 XOM revenue conflicts, one AMZN operating cash
flow conflict and 14 MSFT differences between discrete and cumulative
`DividendsCommonStockCash` disclosures. For AMZN FY2020 Q2 the difference
was USD 1 million. A discrepancy alone cannot determine which figure to
use. The [tests](../tests/test_issuer_filings.py) also cover incompatible
concepts, delayed receipt, conflicting facts and a late amendment that
breaks a previously matched annual sum. These five issuers are a selected
sample. The audit cannot establish representativeness or the original
intra-day release time.

## Quarterly earnings and operating capital

[Financial analysis](../src/qfe_infra/corporate/analysis.py) uses the
visible version of each quarter and its immediate predecessor. An amendment
to the opening balance changes the ratio only once the amendment is known.
The ratio timestamp reflects the later input. A gap leaves averages missing.
Ratios are unannualized. A nonpositive denominator or a missing input
suppresses a ratio and records the reason. A failed accounting identity
raises an error before ratio calculation.

```python
from qfe_infra.corporate.accounting import benchmark
from qfe_infra.corporate.analysis import analyze

rows = analyze(benchmark(), "2024-04-30T00:00Z", nonfinancial=["PLANT"],
               tax_rate=0., operating_cash_fraction=0.)
print(rows[-1]["metrics"]["roic"])  # 15 / 82.5
```

**Earnings and returns.** Cash conversion divides cash from operations by
positive net income. Accruals are net income less operating cash flow,
scaled by average assets. Multiplying the net profit margin, sales over
average assets and average assets over average equity must reproduce
net income over average equity. This DuPont calculation uses parent book
equity. No preferred claim adjustment is made. In the synthetic example
the amendment raises ROE from 15/66.5 to 17/67.5 while cash from operations
less capital expenditure stays at USD 10. The latter is a historical
accounting measure. Interpreting it as a payout to investors would require
additional assumptions about interest, taxes and financing.

**Classification.** For named nonfinancial issuers the calculation treats
short and long debt as financing. Current debt uses `DebtCurrent` when
available. The fallback adds the current portion of long debt and
commercial paper only if both are reported. This proxy may omit other
instruments. Liabilities left after deducting debt are classified as
operating. All assets other than the specified nonoperating share of cash
are assigned to operations. This simplifying assumption can include
marketable securities and other assets unrelated to operations.

- Operating working capital equals current assets less nonoperating cash
  and less current liabilities other than short debt.
- Invested capital equals operating assets less operating liabilities.
  Where equity is available, check against consolidated book equity plus
  debt less nonoperating cash.
- Apply the assumed tax rate to positive operating profit with no immediate
  benefit for losses. Divide after-tax operating profit by the average of
  opening and closing invested capital to obtain quarterly ROIC.

The [tests](../tests/test_issuer_analysis.py) compare both cash assumptions
with hand calculations. With all cash assigned to operations, the original
synthetic ROIC falls from 15/82.5 to 15/106.5. The profit numerator is
unchanged. The historical exercise assumes a 21% operating tax rate for
illustration and excludes JPM from the industrial operating split. At
the final cutoff 64 DuPont products matched direct ROE within 1.12e−16,
94 quarters supplied accruals over average assets and 38 supplied a
working capital change. Only 16 AAPL and three MSFT quarters supported
ROIC. For AAPL FY2024 Q4 the two classifications gave 16.93% and 14.10%
for that quarter. This spread illustrates sensitivity to a balance sheet
classification. The calculation does not estimate the issuer's required
operating cash or its return on new investments.
