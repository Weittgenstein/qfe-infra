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

## Phase 39 · Should we cut exposure or buy protection?

`protect` compares an explicit stock target, half that target rounded down,
and the original stocks with a long index put. Size the hedge by rounding
equity notional divided by index level and multiplier, with a one-contract
minimum. The index need not track the basket. The account must list the
contract in advance. Every stock in the book needs an explicit target.

The input `prices` maps stocks, the index and the put to decision marks.
The premium paid per contract equals its quoted mark times the multiplier.
`put_quote` uses Black–Scholes under Q with ACT/365F, zero dividends and a
fixed rate and volatility. `chain_inputs` can freeze these from a matching
[dated surface](derivatives.md#dated-european-surface) in cents. One
volatility per maturity and the matching continuous zero rate stay fixed
throughout each scenario. The analytical delta measures index units per
position. Official fixing at the exact expiry pays the positive strike
shortfall times the multiplier from the same cash ledger, including zero.
No early exercise, margin, short positions or physical delivery are modeled.

Under P supply equal-probability joint scenarios of stock and index prices at
one future timestamp through expiry. Rank affordable strategies by terminal
CRRA certainty equivalent after commissions at decision prices and enforce a
tail loss limit as a fraction of decision NAV. Expected shortfall averages
the worst `tail` probability mass including fractional boundary mass. Idle
cash earns zero. If no action is feasible the result is abstention. The
scenario comparison assumes full implementation at marks. Gap risk, partial
fills and the subsequent account require separate execution checks.

On the three synthetic states in
[the protection test](../tests/test_investment_protection.py), a 120,000-cent
account buys 100 shares and one ten-unit put in the protected case. A 50%
decline in both stocks and index leaves 118,899 cents after commissions.
The same stock decline with a flat index leaves 68,899 cents. The artificial
100-cent premium is a quoted input, separate from the Q benchmark. The
curve test recovers 4% and 20% on a synthetic chain with a held-out strike
to absolute tolerance 1e−10 and checks the rounded put by call parity.
