# Economic rights, settlement and currency translation

A sale can create an asset before the broker credits cash. A purchase can
consume the investor's spending capacity before the debit appears. When
do these events affect wealth, and which balances can finance a new order?

## Scope decision

Two synthetic statements share a useful invariant. At unchanged holdings and
exchange rates, discharging a recorded obligation moves value between cash and
the outstanding claim, leaving wealth unchanged. The dates and evidence of
payment differ. The optional [statement function](../src/qfe_infra/accounts/settlement.py)
reconstructs this boundary from a complete history. It makes no broker calls.

Existing [daily portfolios](../src/qfe_infra/portfolio.py) credit dividends
at the corporate action. The [investment account](../src/qfe_infra/investment/account.py)
settles on receipt. Keep those conventions for replication. Importing
their already credited balances together with unpaid rights would double
count income. Supply raw postings instead. USD [futures clearing](../src/qfe_infra/accounts/clearing.py)
also handles collateral, variation and final marks. A cash transfer alone
cannot validate those rules or extend the USD chain to other currencies.

## Reconstruct one wallet

Each posting has a stable key, currency, effective time `at`, and
`known_at`, the first time the posted fact was published and available
locally. Use explicit time zones. State amounts in major currency units as
integers, decimal strings or exact decimals with up to twelve fractional
digits. Round fees and tax according to the supplying institution before
booking. No implicit exchange or rounding occurs in the ledger.

| Kind | Amount and link | Economic effect |
| --- | --- | --- |
| `flow` | Positive deposit or negative withdrawal | Changes both settled cash and cumulative external flows |
| `trade` | Signed proceeds, negative for purchases, less a nonnegative fee | Records a claim or payable against the trade-date holdings |
| `dividend` | Gross entitlement less nonnegative withholding | Creates a receivable for eligible holdings |
| `payment` | Signed cash movement linked by `settles` to a trade or dividend | Transfers part or all of the outstanding amount to settled cash |
| `memo` | Informational amount such as a displayed tax credit | Excluded from cash and economic wealth |

Let $B$ denote settled cash, $H$ trade-date marked securities excluding
rights, and $u_j$ the net obligation less linked payments for key $j$.
The settlement constraint gives

$$
V=H+B+\sum_j u_j,\qquad
A=B-\sum_j\max(-u_j,0).
$$

A payment of signed amount $d$ increases $B$ by $d$ and reduces $u_j$ by
$d$. Under this conservative convention every payable reserves its full
amount. Receivables never fund purchases. Negative $A$ identifies a funding
shortfall. Mandates, order reservations, collateral and broker netting would
require separate checks. The function grants no spending authority.

A calendar supplies a provisional `due_at`. Only a payment record releases
the obligation. Repeat imports with the same key and revision must agree
including their original receipt time. A correction supersedes the whole
posting under a higher revision. Select the highest version known by the
cutoff, independently of import order. Corrections cannot change the kind,
currency, economic time or payment link. A revised dividend above a posted
payment leaves the difference due. Overpayments, wrong signs and orphan
payments require reconciliation before valuation. Use a distinct key for
each partial payment. The importer owns stable identifiers and must never
assign a duplicate a new key.

## Translate wealth and flows separately

Supply an aggregate nonnegative `Holdings` mark per traded currency at or
after its latest trade, including zero after liquidation. The caller
reconciles position quantities, price freshness, corporate actions and
entitlement dates. The latest eligible market instant wins, breaking ties by
the time the version became available. For each foreign wallet supply a direct
`Fixing` in base units per local unit. Apply the rate available at each external
flow's effective time, even for a late statement. For rate $X_{c,t}$, local
flow $F_{c,s}$ and interval $(a,b]$ without prior-period corrections,

$$
G = \sum_c \left(X_{c,b} V_{c,b} - X_{c,a} V_{c,a}
    - \sum_{a<s\le b} X_{c,s} F_{c,s}\right).
$$

Each statement retains the visible posting revisions, holdings marks and
direct fixings into its base currency. Before measuring a gain, `gain_since`
replays that history at the opening cutoff and requires the entire opening
statement to match. Import order and exact duplicates have no effect.
Keep earlier versions even after later corrections. An omitted opening
holding, a replaced historical fixing or a newly supplied record presented
as already known at the opening cutoff invalidates the comparison. An old
economic event received later enters only at its actual receipt time.

For example, an AUD 100 deposit translated at USD 0.60 per AUD becomes
USD 70 at an ending fixing of 0.70. The gain is USD 10. Replacing the
original deposit fixing with 0.20 in the second history would falsely add
USD 40 to that gain. The opening replay rejects this changed history.

`gain_since` uses the difference in cumulative translated flows so that
changed external cash postings are also removed. A late correction of prior
income can still affect the change in wealth as known today. For restated
performance rebuild both endpoints on a consistent accounting basis.
The result is a monetary gain including FX exposure. No FX fills, personal
tax benefit or investment return rate are inferred.

## Independent examples

Run the [standalone script](../examples/settlement.py) after installing the
package. Both histories are synthetic conventions chosen for comparison.
They make no claims about actual venue calendars or statutory rights.

```bash
.venv/bin/python -I examples/settlement.py
```

* In the Australian example the old holding earns a dividend, the new
  purchase settles two sessions later and the income receipt arrives after
  its due date. The displayed credit is informational. At fixed marks,
  AUD 8,000 cash plus 6,150 securities, less 2,103 payable, plus 85 net
  rights equals 12,132 before and after both payments. Net gain is AUD 132.
* In the Hong Kong and US example the two wallets settle a session apart.
  Local gains are USD 39 and HKD 190. At the final rate their translated
  sum is USD 63.70. Add USD 40 on the opening HKD balance and USD 1 on the
  later deposit to recover the USD 104.70 change net of contributions.

The [tests](../tests/test_account_settlement.py) use independent rational
arithmetic, randomized posting order, partial receipts and corrections
after payment. Try removing the last dividend receipt, duplicating a
payment, or delaying a fixing past a deposit. Check both value and available
cash. A missing fixing at the deposit cannot be replaced with a future quote.
