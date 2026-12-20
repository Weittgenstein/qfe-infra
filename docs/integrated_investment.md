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

## Phase 41 · What does liquidity change?

`net_orders` aggregates signed sleeve changes before account approval.
`execute` freezes parent lots at a decision close. At the later open the
scheduler sees a midpoint and a depth forecast by instrument. It processes
sales before purchases, then symbols alphabetically. The forecast profile
defaults to 2:5:3 across three windows. Each window receives two fresh
[price-time venues](../src/quant_engine/microstructure/venue.py) with a 3:2
volume split. Each venue has two price levels with a 2:1 split. Venue one
charges a one-cent half spread, venue two adds one cent, and the outer level
costs another two cents per unit. This models temporary book walking with
full replenishment, no permanent impact. `Liquidity` exposes the profile,
first spread and additional impact.

TWAP and forecast VWAP use cumulative rounded lots. Both try the cheaper
venue first each interval and send the unfilled part to the next venue.
The `optimal` plan allocates lots to the cheapest forecast depth across
all venues and intervals, subject to parent size. Nondecreasing marginal costs
make this exact for deterministic capacity and constant midpoints. No
guarantee survives an unexpected queue or funding shock. `capacity_intent`
also shrinks a stock target to those lots whose expected directional gain
strictly exceeds spread, impact and commission. Its forecast is separate
from the deadline mark used for evaluation.

Each IOC leaves one microsecond into its route window. The default outbound
delay is one microsecond plus the zero-based venue number. A rival can consume
lots at five microseconds. The scheduler waits for two microseconds of report
latency before reusing any proceeds. All timestamps in the underlying venue
are nanoseconds. Windows are serialized, separated by the common outbound
delay plus ten microseconds. A zero option mark cannot produce a trade.
Only venue matches update the account. Custody charges the per-lot fee once.

For a signed target change q, signed fills f, decision mark C, open O,
execution prices p and deadline mark D, shortfall before fees per unit is

```text
sum(f) * (O - C) + sum(f * (p - O)) + (q - sum(f)) * (D - C)
```

Multiply by the contract multiplier and add commissions. Positive shortfall
means the real account underperformed the frictionless decision portfolio.
The deadline defaults to the opening midpoint. Never compare shortfall
alone across different parent sizes.

`execution_study()` replays 24 shares against 30 lots. The three schedules
cost 68, 66 and 64 cents. At eight microseconds of outbound latency the
rival takes two lots on each route. The optimized plan fills 18 and costs
60 cents plus 48 cents of opportunity loss. At an expected edge of 2.5
cents the feedback rule requests 12 shares. The common eight-cent realized
increase then favors the larger order. All figures are synthetic. See the
[matched checks](../tests/test_investment_execution.py).
