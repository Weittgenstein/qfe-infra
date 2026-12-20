# N6 · Which replay clock applies?

Choose the input that identifies the outcome being studied. A strategy can
observe minute bars and rebalance at the next open with the
[bar engine](native_replay.md). Estimating a resting order's priority requires
the queue and a venue rule. Changing the time unit to nanoseconds supplies
neither.

| Input or simulator | What advances state | What a gap means |
| --- | --- | --- |
| [CSV bars](backtesting.md#csv-data-and-date-ranges), including `data_format="hft"` | One row per symbol and UTC label. A close instruction can first fill at the next aligned open. Duplicate timestamps within a symbol fail validation. | On the daily union calendar a missing open cancels the order. The last mark can still value an existing position. |
| [Tick headers](ticks.md) | Local receipt time, then input order. Sequences advance within each venue and channel. | A jump invalidates that stream. A late missing packet cannot restore it. |
| [Historical MBP and MBO](book_replay.md) | Received messages update a single security's price levels (MBP) or individual orders (MBO). The receipt cutoff is inclusive. | Invalidate the book immediately. Wait for a snapshot covering the highest sequence seen. |
| [Interactive FIFO venue](venue.md) | Request arrival determines exchange priority. Public updates and private responses reach the trader independently. | The synthetic transport has fixed delays and assumes delivery. A delayed report can leave the local position behind the exchange. |

## What is lost in aggregation?

Two sellers each post three lots at 101 at the same nanosecond. A buyer
sends an immediate-or-cancel order for four lots. Reverse the sellers' input
order and rerun the venue. Both runs have exactly the same sequence of
displayed ask sizes (empty, 3, 6, 3, 2), two trades of 3 and 1 at 101,
and total volume 4. Seller A sells three lots in the first run and one
in the second. Even every price-level update and trade together leave
that allocation unidentified. The order IDs and FIFO rule resolve it.

The exchange matches at 3 ns. At that instant the buyer still sees
six lots offered. At 5 ns the buyer sees two lots, with no confirmed
position. At 8 ns the private reports bring the position to four and
cash to −404 ticks. This venue allows borrowing and short sales and
starts all balances at zero. The example charges no fees.

Now use those two aggregate bars as consecutive intraday observations,
with one share per lot and USD 1 per tick solely for this comparison.
Both bar backends fill a funded seven-share instruction at the second
open of 101. The model imposes no displayed-depth constraint and cannot
use the coming bar's final volume at its open. Rerunning the venue with
the larger request fills only six lots and expires the remainder.

## Reuse decision

Retain separate schedulers and accounts. Share deterministic ordering
tests, cutoff checks, explicit array ownership, versioned native calls
and independent reconciliation. The [book](../src/qfe_infra/microstructure/book.py)
already uses the streaming tick tracker. Keep the two batch interfaces
distinct. Packed message headers carry sequence domains and dual clocks.
The cash replay consumes aligned price matrices and signed shares.
Benchmark any new venue kernel against complete book transitions and
responses before adopting it. Neither header scan rates nor bar replay
rates measure matching capacity.

Run the [synthetic comparisons](../tests/test_replay_clocks.py) from the checkout.
The native cases use the optional Linux CMake and C++20 toolchain.

```bash
.venv/bin/python -m pytest -q tests/test_replay_clocks.py
```

These tests establish behavior under specified ordering and latency
assumptions. They provide no estimates of real queue position, network
latency or market impact.
