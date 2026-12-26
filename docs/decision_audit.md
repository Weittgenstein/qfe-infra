# Can the strategy have submitted that order?

A hypothetical account invests USD 1,000 at the next open. A close of USD 100
suggests ten shares. The eventual opening price of USD 110 suggests nine.
A perfectly balanced ledger of nine shares still leaves an economic question.
How did the investor know to submit nine shares before the auction?

## Separate the clocks

For a release, use the later of publication and local availability. Every
training label must be known by the fit, every signal input by signal time,
and every sizing input by the decision. The
[order audit](../src/qfe_infra/decision_audit.py) checks that

$$
t_{fit} \le t_{signal} \le t_{decision} \le t_{submit}
< t_{execute} \le t_{receipt}, \qquad t_{execute} \le t_{settle}.
$$

Use [UTC-aware observations](integration.md). Equal signal and decision times
assume the input is already usable at that instant. Within the resolution
of the timestamps a same-tick submission and execution is ambiguous. Resolve
ordering separately before using this check. Settlement here is a supplied
timestamp. An account audit must still reconcile the actual postings.

## Recompute the size and delay the hedge

An investor owns puts on 100 shares. At the close, compute the offsetting
stock hedge from the Black–Scholes delta under constant volatility and no
dividends. Hold the hedge size fixed until the next opening auction. The
opening price enters the simulation only after the decision.

```python
from qfe_infra.decision_audit import Fill, audit_order
from qfe_infra.derivatives import EuropeanOption, greeks
from qfe_infra.integration import ExecutionClock, Observation, Quantity
from qfe_infra.stochastic import GBM

close = "2024-05-02T20:00Z"
opening = "2024-05-03T13:30Z"
receipt = "2024-05-03T13:30:01Z"
clock = ExecutionClock(close, "2024-05-03T13:25Z", opening, receipt, "2024-05-07T18:00Z")
unit = Quantity("USD/share", "event", "price", "stock", "nominal USD")
mark = Observation("A", "close", unit, 100, close, close, close, "synthetic")
auction = Observation("A", "auction", unit, 110, opening, opening, receipt, "synthetic")

def hedge(signal, sizing):
    spot, = signal
    model = GBM(spot=spot.read(unit), volatility=.2, measure="Q", drift=.02)
    put = EuropeanOption(kind="put", strike=100, maturity=.25)
    return round(-100 * greeks(model, put).delta)

check = audit_order(clock, instrument="A", order_id="hedge-1", signal_at=close,
                    signal_inputs=(mark,), sizing_inputs=(), rule=hedge, submitted=46,
                    fill=Fill("hedge-1", 46, auction, assumption="Full opening allocation"),
                    benchmark=mark)
assert check.status == "conditional" and check.gross_shortfall == 460
```

Here $d_1 = 0.1$, so the put delta is approximately $-0.46017$.
The signed quantity times the price change gives the gross shortfall on
matched shares, $q(P_{fill}-P_{benchmark})$. A sale below the benchmark
also has positive cost. The result excludes commissions, carry, unmatched
shares, hedge P&L and margin. The [execution study](professional_execution.md)
addresses richer execution costs. The zero-delay mark serves only as a
comparison. A price observed at the close offers no guarantee of trading
there. Replace the opening price with USD 90 and verify the submitted
quantity stays fixed while shortfall becomes negative.

## What the evidence establishes

* With no fill, the status is `unidentified`. A candidate execution clock
  and displayed queue cannot establish an individual allocation. Never
  treat this status as a zero fill.
* An `assumption` labels a conditional assignment of shares to an observed
  mark. Vary queue priority to explore partial fills. A `receipt_id` instead
  yields `reported` for a matching order, instrument, quantity and clock.
  The caller authenticates the receipt and supplies the true arrival time.
* This interface audits one cash equity match per call. Aggregate partial
  quantities, duplicate receipts, reserved cash, positions, settlement
  and fees still need an [account check](account_integrity.md).
* Pass optional observed restrictions as `tradable` (a flag) and `sellable`
  (a stock in shares). These constrain sizing. Apply market-specific
  restrictions again at submission and execution. An omitted restriction
  is outside the audit.
* The study supplies a deterministic sizing function. Record parameters
  and assumptions and keep future outcomes out of its process. A Python
  callback could read an undeclared global. The audit verifies declared
  evidence and a recomputed quantity. It cannot establish program isolation.

The [tests](../tests/test_decision_audit.py) include a balanced but
future-dependent simulated account, delayed labels, an amended close,
microsecond order timing and a conditional hedge. Try moving a signal input
past its cutoff while keeping it available before submission.

One release can play several roles only with the same content. An amendment
requires its own publication clock. Training labels must be observed outcomes.
Both benchmark and match require a three-letter currency per share (for example
`USD/share`). Convert lot quotes first. Matching two identical lot units still
leaves a factor-of-lot-size error when multiplied by a share count.
