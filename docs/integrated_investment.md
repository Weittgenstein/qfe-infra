# Investment decisions, execution and custody

The simulation in `qfe_infra.investment` uses a long-only USD account, integer
cents, whole shares or contracts and explicitly zoned timestamps. It has no
broker connection. These rules apply to this account. Existing daily and paper
account conventions remain separate.

## Phase 38 · From research to an account

An `Intent` carries absolute targets in lots. Omitted positions stay in the
account. Use `EXIT` with explicit zeros to liquidate, `REDUCE` for decreases,
or `REBALANCE` for a new allocation. `HOLD` records a decision to maintain
exposure. `ABSTAIN` records insufficient evidence. `BLOCKED` records a veto.
The latter three never submit trades. The optimized daily replay also records
an empty prediction cross-section as abstention. Its decision remains on the
calendar with zero turnover and unknown portfolio volatility when invested.
On a nonempty cross-section its existing eligibility and exit rules still apply.

```python
from qfe_infra.investment import Account, Intent, Mandate, audit

book = Account(10_100, mandate=Mandate(assets={"A"}))
book.approve(Intent("REBALANCE", {"A": 100}), "2025-01-02T21:00Z", {"A": 100})
order = book.submit("A", 100, 100, "2025-01-03T14:30Z")
book.receive(order, "venue/1", 40, 98, "2025-01-03T14:30Z", "2025-01-03T14:31Z")
assert book.reserved == 6_060
book.cancel(order, "2025-01-03T14:31Z")
book.end("2025-01-03T14:31Z")
assert audit(book)["cash"] == 6_140
```

The host supplies the mandate and custody operations. Approval checks permission,
universe, investment budget, per-name value and total option premium at decision
marks. Limits on target value are pretrade checks. Price movement can raise
subsequent exposures. At submission the account enforces signed parent size,
reserves purchases at limit plus commission and never spends expected sale
proceeds. It processes one live child at a time. An exchange match becomes a
position and settles immediately at report receipt. Earlier submissions and
fills must be resolved before cancellation or another decision. Retries with
the same match ID and economics are idempotent. The host must supply reports
in receipt order and terminal cancellations only after all previous trades.
This deliberately omits settlement credit and cross-day live orders.

The independent event fold checks reserves, approvals, side, timing, fees,
positions, cash, old-share dividends and forward splits. It detects accounting
inconsistency within the supplied record. Establishing the authenticity of
prices, reports and grants requires external evidence.
