# Daily backtesting reference

[QFE Infra](../README.md) uses an event-driven simulator to replay one
strategy across multiple equities. The four queued event types are `MARKET`,
`SIGNAL`, `ORDER` and `FILL`. Order status changes use direct callbacks.

For fixed signed instructions across independent accounts see
[batch replay](native_replay.md#n5). The optional C++20 account uses
the same close decision and next-open execution convention.

## Examples

```bash
.venv/bin/python -m qfe_infra --help
.venv/bin/python examples/run_backtest.py
.venv/bin/python examples/run_grid_search.py
.venv/bin/python examples/replay_targets.py --dynamic --compare --max-turnover 0.25
```

The first two Python scripts exercise moving averages and parameter sweeps.
The last compares rebalancing frequencies with dynamic membership and costs.
See the [quickstart](../README.md#quickstart) for a minimal buy-and-hold example
and the [strategy tutorial](extensions.md) for a standalone Python project.

## Code map

Use `qfe_infra` in your project. Its [source tree](../src/qfe_infra/)
follows the public import paths.

```text
src/qfe_infra/
  event.py          Events and order-status notifications
  config.py         Validated configuration and UTC timestamps
  instruments.py    Versioned contract terms and daily equity validation
  accounts/         Opt-in futures clearing, margin and multi-fill equity order ledgers
  futures.py        Individual expiries, dated settlement prices and margin requirements
  data.py           DataHandler and standard/HFT CSV adapters
  universe/         Daily research panels and membership changes
  research/         Forward labels, sample splits, diagnostics and offline reports
  ml/               Features, model selection, walk-forward forecasts and audited replays
  factors/          Daily factors, operators, preprocessing, storage and audits
  fundamentals/     Versioned quarterly statements and point-in-time panel enrichment
  allocation/       Close-time multi-factor scoring and long-only targets
  risk/             Covariance, exposures, constrained allocation and realized attribution
  comparison/       Matched benchmark, account reconciliation and HTML reports
  strategy.py       Strategy interface and fill/order callbacks
  strategies/       Buy-and-hold, moving-average and periodic target strategies
  portfolio.py      Sizing, cash reservations, accounting, snapshots
  execution.py      Next-bar-open simulated execution
  backtest.py       Component assembly, queue dispatch, run lifecycle
  replay.py         Fixed signed orders across independent cash accounts
  performance.py    Returns, Sharpe ratio, drawdowns
  result.py         Structured results and exports
  optimisation.py   Independent sequential parameter experiments
  datasets/         Offline storage, shared identifiers and session calendars
    __main__.py     Data CLI entry point
    config.py       PostgreSQL connection settings
    models.py       Validated DailyBar contract
    providers/      Tiingo HTTP adapter and normalization
    tiingo_pipeline.py  Download archival and ingestion orchestration
    store.py        Transactional ingestion and scoped queries
    export.py       CSV snapshots and provenance manifests
    migrate.py      Ordered, checksummed SQL migrations
    migrations/     Packaged database schema SQL
  __main__.py       Command-line entry point
tests/              Acceptance tests
examples/           Runnable examples and synthetic data
docs/               Data guides, migration guide, roadmap, publication checklist
```

Suggested reading order: `examples/run_backtest.py` -> `Backtest.__init__()` ->
`_run_backtest()` -> `_handle_market()` ->
`Portfolio.update_signal()` -> `SimulatedExecutionHandler.on_market()` ->
`Portfolio.update_fill()` -> `_output_performance()`.

## Python API

Run from the project root after [installation](../README.md#quickstart).

```python
from qfe_infra import Backtest, BacktestConfig
from qfe_infra.strategies import MovingAverageCrossStrategy

config = BacktestConfig(
    csv_dir="examples/data",
    symbol_list=("DEMO",),
    initial_capital=100_000,
    base_quantity=100,
    commission_per_share=0.013,
    minimum_commission=1.30,
    slippage_bps=5,
    periods_per_year=252,
)
result = Backtest(
    config,
    strategy=MovingAverageCrossStrategy,
    strat_params_dict={"short_window": 2, "long_window": 4},
).simulate_trading()
print(result.metrics)
print(result.fills)
output_path = result.save("outputs")
```

`simulate_trading()` returns a `BacktestResult`. Each `Backtest` runs only once.
Create a fresh instance for another experiment to isolate iterators, queues,
positions, and strategy state.

## Dated instruments

Use the optional [contract history](../examples/data/instruments.json) to check
which terms apply before each open. Install the `research` extra for exchange
calendars. The original symbol-only API and CLI still work without this extra.

```bash
.venv/bin/python -m qfe_infra --csv-dir examples/data --symbols DEMO \
    --instruments examples/data/instruments.json --end 2024-01-12
```

This run ends at USD 100,398.70 after nine bars. The ten-bar quickstart
includes a synthetic observation on 2024-01-15. Calendar validation rejects
that observation because the exchange was closed.

```python
from qfe_infra import Backtest, BacktestConfig
from qfe_infra.instruments import InstrumentRegistry

terms = InstrumentRegistry.read("examples/data/instruments.json")
future = terms.as_of("IDXMAR24", "2024-01-03")
print(future.tick_value)  # 0.25 × 50 = 12.50 USD per contract
config = BacktestConfig("examples/data", ("DEMO",), end_date="2024-01-12")
result = Backtest(config, instruments=terms).simulate_trading()
print(result.metadata["instruments"])
```

Each JSON array entry is one complete [Contract](../src/qfe_infra/instruments.py)
version. Python callers can pass a sequence of contracts to `InstrumentRegistry`.

- Use the same stable `instrument_id` for the CSV stem, `symbol_list`, orders and
  holdings. Keep ticker changes in [security history](../src/qfe_infra/datasets/history.py).
  IDs, venues and calendar codes follow the uppercase dataset identifier rules.
  Each futures expiry needs its own ID. Lookup includes the expiry date and
  makes no claim about tradable hours or final settlement.
- Specify `asset_type` (`equity` or `future`), `venue`, `calendar`, a three-letter
  `settlement_currency`, positive `multiplier` and `tick_size` as decimal strings
  or integers, and a positive integer `lot_size`. Equities have unit multiplier.
  Only futures take an `expiry`. For the [futures chain](#futures-sessions)
  also supply `product`, `last_trade` and `final_settlement` together.
- Supply the `effective` date, timezone-aware `published_at` and `available_at`,
  a nonsecret `source` and a `revision`. For `InstrumentRegistry.as_of` both
  timestamps must precede UTC midnight. Among eligible versions effective by that day,
  the latest effective date wins, then the latest publication. Ties fail.

With the registry enabled, the daily account accepts USD equities on XNYS,
XNAS, ARCX and XASE using the shared XNYS session dates. It checks observed
bars against the calendar and requires the configured lot (`--lot-size`) to be
a multiple of the contract lot. Sizing, odd-lot exits, execution prices and
fees retain the [cash account rules](#account-and-cost-assumptions). Tick size
describes the contract. It does not round raw bars or simulated fills.

Each ID needs known terms from its first observed bar, including warmup.
On a union timeline a later missing bar retains its prior mark and still
checks the day's terms. Strategy callbacks can read `self.bars.current_contracts`,
a read-only mapping by ID. The summary records each applied version with
`first_used` and omits unused instruments and future revisions. Futures orders,
margin, settlement and continuous series are outside this account.

## Futures sessions

The [synthetic IDX example](../examples/futures_inputs.py) uses two quarterly
expiries. Its hours, closures and lifecycle dates are fixture assumptions.
The venue code does not imply exchange coverage.

```python
from examples.futures_inputs import demo_chain

chain = demo_chain()
stamp = "2024-03-13T22:00Z"  # Wednesday evening in Chicago
print(chain.calendar.session_at(stamp).day)                # 2024-03-14
print(chain.front(stamp).instrument_id)                     # IDXMAR24
print(chain.front(stamp, roll_sessions=1).instrument_id)    # IDXJUN24
```

Supply a fixed `FuturesCalendar` with one explicit [open, close) interval
per trading date and a separate map of clearing dates to mark times. The dates
label the venue-local close or mark. All instants require time zones. Include
shortened sessions, omit holidays and cover the entire lifecycle through final
settlement. Times outside a trading interval fail lookup.

`FuturesChain.contracts_on(day)` takes a venue date. It selects the latest
effective version of each expiry with **both clocks strictly before the actual
open**, including for a session that starts the prior evening. Product,
last trading date, expiry and final settlement date are fixed per ID. Trading
ends at the close of `last_trade`. `front(when, roll_sessions=N)` chooses the
nearest remaining expiry after excluding each contract's last N trading
sessions. An empty selection raises an error. Choosing a contract leaves
all holdings unchanged.

## Settlement and margin inputs

Load the [synthetic price and margin archive](../examples/data/futures.json)
with `FuturesInputs.read(chain, path)` or pass `Settlement` and `MarginRequirement`
rows to `FuturesInputs(chain, settlements=..., margins=...)`. Each row carries
an individual ID, publication and availability instants, source and revision.

```python
from datetime import date
from examples.futures_inputs import demo_inputs

inputs = demo_inputs()
day = date(2024, 3, 12)
print(inputs.settlement("IDXMAR24", day, as_of="2024-03-12T21:00Z").price)  # 101.25
print(inputs.settlement("IDXMAR24", day, as_of="2024-03-13T13:10Z").price)  # 101.50
print(inputs.margin("IDXMAR24", date(2024, 3, 13)).initial)                # 5000
print(inputs.margin("IDXMAR24", date(2024, 3, 14)).initial)                # 5500
```

- A `daily` mark is due on each scheduled clearing date through last trade.
  A single `final` mark uses the last trading session's terms on the final
  settlement date, replacing the daily mark if the dates coincide. A clearing
  date without trading uses the most recent open's terms. Publication cannot
  precede the scheduled mark. The latest publication with both clocks at or
  before `as_of` wins for that exact ID and date. No close, previous settlement
  or other expiry can fill a missing price. This fixture uses positive prices.
- Initial and maintenance requirements are positive USD amounts per contract
  with up to two decimal places and maintenance at most initial. A new rate
  applies at the first eligible trading open on or after its effective date. Use the same strict
  pre-open clocks and version ordering as the contract. Missing rates fail
  lookup. Duplicate publication keys within a clearing or effective date fail
  archive validation.

### Variation margin check

Run `.venv/bin/python examples/futures_inputs.py` for JSON with the two front
contract selections and two separate fixed-position checks. Both checks hold
the **March** contract from the March 12 open at 100 through its final mark.
They use a multiplier of 50 USD per point and a 21:00 UTC cutoff on each
listed date. The June quote on March 14 never enters either calculation.

| March 2024 | Mark | Basis | Long 2 (USD) | Short 3 (USD) |
| --- | ---: | ---: | ---: | ---: |
| 12 | 101.25 | 100.00 | +125.00 | -187.50 |
| 13 | 100.50 | 101.25 | -75.00 | +112.50 |
| 14, last trade | 102.00 | 100.50 | +150.00 | -225.00 |
| 18, final | 101.75 | 102.00 | -25.00 | +37.50 |
| **Total** | | | **+175.00** | **-262.50** |

```python
from datetime import date
from examples.futures_inputs import demo_inputs
from qfe_infra.futures import variation_margin

inputs = demo_inputs()
cutoffs = {date(2024, 3, d): f"2024-03-{d}T21:00Z" for d in (12, 13, 14, 18)}
flows = variation_margin(inputs, "IDXMAR24", entry_day=date(2024, 3, 12),
                         entry_price=100, quantity=2, cutoffs=cutoffs)
print(sum(flow.amount for flow in flows))  # 175.00
```

Use the [normal futures rounding convention](https://www.cmegroup.com/clearing/files/CME-Money-Calculations-Futures-and-Options.pdf)
for this example. Round each price times the multiplier to cents per contract
with decimal half-up rounding. Subtract the rounded basis value from the
rounded mark value, then multiply by the signed number of contracts. Entry
must respect the trading tick and lot. Published settlements can have finer
precision. A multiplier change during the check is unsupported.

Supply every scheduled cutoff from entry through the last requested mark.
Each cutoff must precede the next scheduled mark. Every basis after entry
is the previous price frozen at its own cutoff. The March 12 correction
arrives the next day and leaves that basis unchanged. This check does not
book corrections, collateral, fees, transfers or rolls.

## Futures account

Run `.venv/bin/python -m examples.futures_account` for the
[synthetic roll](../examples/futures_account.py). The [clearing API](../src/qfe_infra/accounts/clearing.py)
accepts `clear_futures(inputs, orders, opens=..., cutoffs=..., capital=..., fee=...)`.
Use unique `OrderEvent` IDs at the previous venue close and positive decimal
open quotes keyed by session date and individual expiry ID. Include every
trading or clearing date in the interval. Statement cutoffs start at the later
of close and scheduled mark and precede the next open or mark. A trading fill
requires same-day clearing. Positions can carry without a mark. Final cash
settlement extinguishes inventory and releases collateral.

Orders fill in input order at the next open. Close the old leg first to release
collateral. Charge USD per contract per side. Reject the replay if a trade
increasing or reversing exposure cannot fund gross initial requirements from
banked cash after fees. No credit for pending gains, spread discounts or
continuous prices. At each cutoff, bank the change in rounded contract value
on carried lots plus the change from each fill to the mark. Earmark full
[initial margin](https://www.cmegroup.com/education/courses/introduction-to-futures/margin-know-what-is-needed)
within cash. NAV equals settled cash. Report any maintenance shortfall separately.

A changed last mark books the signed prior quantity times its value change
on the first statement that sees it. Use the revised endpoint for the next
variation. Revisions to an already superseded endpoint net to zero across
adjacent flows. Final marks remain correctable after expiry. Earlier statements
stay frozen. Pass the statements and original inputs to `reconcile_futures` to
revalue all historical fills independently in integer cents. The audit
rechecks opening funds before applying gains. Carrying inventory through a
multiplier change fails. After flattening, a new position uses the next
effective terms while old fills retain their original multipliers.

Buying two March contracts at 100, rolling at 102 into June at 112 and closing
at 112.25 earns USD 225 gross. Eight contract sides cost USD 16. Starting at
USD 15,000 the four cash balances are 15,121, 15,046, 15,188 and 15,209.
The second includes a +25 correction and −100 variation. The 10-point
cross-expiry price gap produces no P&L.

## Equity margin account

Run `.venv/bin/python -m examples.margin_account` for the synthetic stress case.
The [opt-in replay](../src/qfe_infra/accounts/equity.py) takes
`replay_equities(sessions, orders, capital=..., policy=Policy(...))`.
Use increasing `Session(day, opens, closes, short_limits)` observations, a fixed
universe of raw USD equity marks in whole cents and unique `OrderEvent` IDs.
Each UTC date label represents the close decision, with matching from the
following supplied session's open. Supply complete session dates and avoid
splits and dividends in this replay. The original `Backtest` handles those actions.

These are synthetic house rules for studying [margin risk](https://www.finra.org/sites/default/files/InvestorDocument/p005897.pdf).
Set initial and maintenance fractions on gross marked exposure, rounded up to
cents. Defaults require full funding and provide zero stock loans. Specify each
symbol's maximum short shares per session. Check both funding and loans at
submission and execution. Short proceeds remain in cash. Reserve the current
short market value against that cash before computing the debit. The prior
close's positive debit and gross short value accrue separate simple charges
at annual `debit_rate` and `borrow_rate` for elapsed calendar days (ACT/365),
each rounded half up to cents before the next open. No interest on credit balances.

A close below maintenance or a recalled stock loan triggers full liquidation.
Block new orders and exit each position at its next available open, retaining
the instruction through missing quotes and price recoveries. A negative cash
balance after liquidation remains a debt. No external top-ups. The synthetic
weekend case charges USD 1.20 interest and 1.50 stock borrow, breaches
maintenance by 874.70 and closes one side a day later than the other. Final
NAV is 3,150.95 after 4.00 in commissions and 5.05 in financing costs.
[reconcile_equities](../src/qfe_infra/accounts/audit.py) checks routing by
deterministic replay, then rebuilds the account independently using rational
arithmetic, source opens, marks and the reported executions.

### Order changes and partial fills

Run `.venv/bin/python -m examples.order_replay`. Mix `OrderEvent` with
`Amend(day, order_id, revision, quantity)` and `Cancel(day, order_id, revision)`
at session closes in `replay_equities`. Orders start at revision 1. In the
[FIX quantity convention](https://www.fixtrading.org/wp-content/uploads/download-manager-files/Order-State-Changes.pdf),
the replacement quantity includes every earlier execution. Keep side, symbol,
ID and cumulative fills fixed. An accepted change increments the revision.
An unfunded amendment leaves the original order working. Invalid references,
stale revisions and amended totals at or below executed shares fail the replay.

Supply optional integer `Session.capacity` per symbol at the open. This is
exogenous executable size, independent of future daily volume. Omitted caps
are unlimited. Zero retains a working order. A missing open cancels ordinary
orders. Forced exits retry until flat, using a new order for each tradable
slice. Only one ordinary order per symbol can be live. A gap, loss of borrow
or maintenance breach can terminate the remainder. Filled shares stay booked.
The final statement retains working orders for prefix comparisons. Submit
an explicit cancellation to release a reservation at the final close.

Execution IDs pair order ID with fill sequence. Charge the increase in
`max(minimum, cumulative shares × per_share)` across all revisions, starting
at zero before any fill. Reprice reservations at each close for the change
in absolute exposure times initial fraction, rounded up to cents, plus the
unpaid fee, floored at zero. Release on termination. In `OrderState`,
`remaining` includes abandoned shares and `leaves` counts only active shares.
The example buys 3, 4 and 2 shares, increases the original 10 to 12 and
cancels 3. Total fees are USD 1.80 and final cash is 98.20.

### Paired and linked orders

Run `.venv/bin/python -m examples.paired_orders` to compare two non-atomic
execution paths. Pass [OrderGroup](../src/qfe_infra/accounts/groups.py)
objects alongside ordinary orders and revisions in `replay_equities`.

```python
from qfe_infra.accounts.groups import OrderGroup
from qfe_infra.event import OrderEvent

long = OrderEvent("buy", "spread", "A", "2024-03-04", "MKT", 10, "BUY")
short = OrderEvent("sell", "spread", "B", "2024-03-04", "MKT", 5, "SELL")
pair = OrderGroup("spread", long, short, mode="pair")
```

- `pair` submits both legs on distinct symbols at the same close. Match in
  declaration order. An earlier fill stands if the later leg fails.
- `linked` waits for the parent to fill completely. Submit the child at that
  day's close with a fresh risk check. The earliest possible fill is the
  following open. The child may close the parent's symbol.
- Use unique group and order IDs. Rejection or cancellation (including a
  user cancellation) fails the group and cancels the outstanding peer. An
  unsuccessful amendment leaves the group live. Any corrective trade needs
  its own instruction. There is no rollback or implicit hedge.

Statements mark cumulative executions attributable to each group at every
close. Signed leg values give gross and net exposure. For positive target
sizes `n,m` and filled magnitudes `x,y`, remove the matched fraction
`min(x/n, y/m)` of each leg at its current revision. The remaining signed
quantities can be fractional and are reported exactly. The audit checks them
independently via `x*m - y*n`. At prices 10 and 20, fills of +10 and −2
against targets +10 and −5 leave six unmatched A shares worth USD 60.
A linked child that never fills leaves all ten worth USD 100. Group
attribution excludes unrelated and later liquidation trades. Use account
positions for current holdings. Matching the ratio does not ensure market neutrality.

### Daily stock parity

`.venv/bin/python -m examples.account_parity` runs the original cash book and
replays its orders in the new ledger with full funding, zero slippage, no
shorts and unlimited capacity. Add `--snapshot PATH` for the first five
sessions of a checked raw snapshot. `Session.from_panel(panel, day)` requires
fully tradable observations, cent quotes and no corporate actions. Resolve
the panel day at UTC midnight even when passed a different zone's timestamp. Never
round a fractional-cent source quote silently. The example checks each fill,
cumulative commission, positions, reservations, cash and NAV, including both
independent audits. The original simulator retains corporate-action handling.

### Opening position limits

Run `.venv/bin/python -m examples.open_limits` to check a synthetic three-stock
portfolio at zero and 50 basis points of slippage. Add `--snapshot PATH` for
a [raw USD snapshot](datasets.md#csv-snapshot-contract) with three fully
observed stocks. Include dividends and splits where applicable.

The [check](../examples/open_limits.py) rotates targets of 39.5%, 39.5%
and 10% across the sorted symbols every fifth close, starting at the first
close. The cap is 40%. An independent Decimal ledger checks each proposed
buy against the opening marks, then follows the recorded fills to reconcile
daily shares, cash and equity. This isolates each decision even if an
incorrect rejection changes later orders. The exercise requires a funded
order stream. It allows weight rejections and split cancellations, and
stops on other constraints. See the [historical comparison](validation.md#s5-engineering-reliability-and-compatibility).

## Result files

Each save creates a unique directory containing `equity.csv`, `positions.csv`,
`orders.csv`, `fills.csv`, `signals.csv`, `order_updates.csv`, and `summary.json`.
The summary records metrics, configuration, component names, runtime versions,
CSV SHA-256 hashes, source paths, and data time ranges.

Grid searches also save `experiment.json` and `summary.csv`, with individual
results under `runs/`. Existing runs are not overwritten. If an experiment fails,
completed runs remain, but the final grid summary is not written.
Exports may contain absolute local paths: review them before sharing.

## Event timing and execution

A bar's timestamp labels its period. Open and close are logical phases within
that label, not separate exchange timestamps. A fill must satisfy
`fill.timeindex > order.datetime`. Simulation time is independent of wall-clock time.

1. Advance one bar on the shared timeline and emit `MARKET`.
2. Apply reported dividends and splits, mark at opening prices and match surviving orders.
3. Queue and process each `FILL`, updating the account before matching the next order.
4. At the close, mark positions at closing prices, calculate `SIGNAL` events,
   and turn them into pending `ORDER` events.
5. Record the closing snapshot, including fills, fees, and new cash reservations.

An initial account row is recorded one nanosecond before the first trading bar,
with normalized equity of 1. It is an accounting baseline, not an extra bar,
and is excluded from the Sharpe return observation count.

At end of data, pending orders are cancelled and reservations released. There is
no duplicate market event, extra snapshot, or forced liquidation. The final
snapshot reflects released cash; cancellation history remains in the order records.

`on_fill()` and `on_order_update()` synchronize strategy state only; they must not
emit signals. Signals are allowed only during the tradable close phase in
`calculate_signals()`. Overrides should call parent callbacks to preserve
`positions` and `pending_symbols`.

## CSV data and date ranges

Provide one header-bearing `<symbol>.csv` per symbol, with columns:

```text
datetime,open,high,low,close,volume
```

Columns are identified by name, not position. Names are normalized for case,
surrounding whitespace, and spaces. `Date` and `timestamp` are aliases for
`datetime`; `Adj Close` and `adjusted_close` map to optional `adj_close`.
The HFT adapter accepts additional columns such as `vw_av_price` and `num_trans`
while reusing shared replay; it is not a high-frequency market simulator.

The reader sorts timestamps and rejects missing required columns, missing or
duplicate timestamps, nonfinite numeric data, nonpositive prices, negative volume,
and inconsistent OHLC bounds. Naive timestamps are interpreted as UTC; aware
timestamps are converted to UTC.

`start_date` and `end_date` are exact, inclusive timestamps. A date-only value
means midnight, not the entire day. For intraday data, supply an explicit
end-of-day timestamp if that is the intended boundary.

`warmup_bars` exposes a specified number of shared bars before `start_date`,
without orders or trading snapshots. Insufficient history raises an error.
Without a start date, the first `warmup_bars` observations are used for warm-up.
The moving-average strategy also requires a complete `long_window`.

Default `alignment="intersection"` retains timestamps present in every symbol.
`alignment="strict"` requires identical input timelines after end-date filtering.
`alignment="union"` preserves standard daily sessions with missing bars.
See [valuation and cancellation rules](universe.md#daily-union-replay).
There is no forward filling: missing bars do not become artificial tradable data.
Metadata records pre-alignment and replay counts. Different calendars or
frequencies can discard substantial data under intersection alignment.

## Daily dividends and splits

For stored daily prices, use the [format 2 export](datasets.md#csv-snapshot-contract).
Standard CSVs can also supply paired `div_cash` and `split_factor` columns
(aliases `divCash` and `splitFactor`). Use UTC-midnight session labels and
0 and 1 on ordinary days. Omitting both columns assumes no events.
Intersection alignment fails if it would drop a reported event from the
replay period, including warm-up.

The simulator credits `shares_before * div_cash` before matching opening orders,
then multiplies prior holdings by `split_factor`. A same-day buyer receives
no dividend. A same-day seller keeps it. Cash becomes available on the event
date because the input has no payment date. Taxes, delayed settlement and
reinvestment are outside the model. Check the provider's per-share basis
before using simultaneous dividends and splits.

A split cancels that symbol's pending orders and releases their reservations.
The strategy may submit a new order at the close. Full exits can sell an odd
lot, but a fractional post-split share count stops replay. No cash-in-lieu
price is assumed. Warm-up only affects history. Trading-period events appear
in `result.corporate_actions` and, when present, `corporate_actions.csv`.

For example, 100 shares at $100 become 200 shares at $49 after a factor of 2
and a $2 dividend per prior share. The position is worth $9,800 and cash
increases by $200, preserving the original $10,000 before trading costs.

The daily return is `(close * split_factor + div_cash) / prior_close - 1`.
`get_adjusted_closes(symbol, N)` scales earlier closes by
`close / (close * split_factor + div_cash)` for each subsequent published
event in the window. Raw bars and earlier account snapshots remain unchanged.

## Account and cost assumptions

These rules describe the default `Backtest` cash account. The opt-in
[futures](#futures-account) and [margin](#equity-margin-account) replays have
separate execution and funding policies.

- Matching and valuation always use raw OHLC. The built-in moving average
  uses closes adjusted for events published so far. Provider `adj_close` remains
  available to custom research. Delisting settlement and foreign exchange are unsupported.
- Each run has one strategy ID and may trade multiple equities. The account is
  long-only, unleveraged, and single-currency. `SHORT` signals are rejected.
- For `LONG`, entry size is `floor(base_quantity * strength / lot_size) * lot_size`.
  A zero rounded quantity raises an error. Existing long positions are not added
  to; `EXIT` closes the actual full position.
- [Target batches](allocation.md#executing-a-batch) support additions and
  reductions. Buys may depend on earlier sales in the batch. Reservations
  cover only existing cash.
- Buy estimates use the current close, slippage, and commission. Only one
  pending order per symbol is allowed. Cash and `max_position_weight` are checked
  again at the next open. A gap can reject the entire order. Processing order
  can affect which trades succeed when cash is scarce.
- Each fill updates shares and cash at its execution price, including slippage
  and commission. All available opening marks stay fixed during matching.
  For each proposed buy, value the resulting position at its open and divide
  by projected account equity at those marks, including the proposed costs.
  For example, after a USD 3 loss to slippage on the first buy, a second
  position worth USD 398 with USD 3.98 of slippage would weigh
  `398 / (1000 - 3 - 3.98) = 40.08%`. A 40% cap rejects that order.
  This check applies to the security being bought. Later costs or price
  changes can move an existing position above the cap without forcing a sale.
- Sells require existing holdings and sufficient resulting cash after fees and
  other reservations.
- Commission is `max(minimum_commission, quantity * commission_per_share)`.
  This is a configurable model, not a statement of any broker's current pricing.
  Fixed basis-point slippage raises buy prices and lowers sell prices.
- Only market orders and full fills are supported. There is no order book,
  spread model, execution-latency model, volume participation limit, or partial fill.
  Daily volume is unavailable at the open. Union replay blocks new orders at zero-volume closes.
- `FillEvent` separates per-share `fill_price` from `quantity` and requires an
  explicit commission. Identical repeated fill IDs are ignored; conflicting
  duplicates, unknown orders, and partial fills raise errors.

## Metrics and research limitations

`total_return` and `max_drawdown` are fractions: `0.05` means 5%.
Sharpe uses a zero benchmark, sample standard deviation (`ddof=1`), and configured
`periods_per_year`. Insufficient observations or zero volatility produce
`None` (`null` in JSON), not infinity.

Drawdown duration counts snapshot observations, not calendar days, and includes
unrecovered drawdowns. Annualization must match the actual return sampling period.
A parameter sweep on the same sample is not out-of-sample validation.

This software is for learning and research, not investment advice or a guarantee
of trading performance. Review model assumptions before interpreting results.
