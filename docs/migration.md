# Migration from the reference code to v0.1.0

This guide describes the initial migration from the book reference implementation.
The later [N1–N7 replacement](native_replay.md) retains strategy callbacks and
the public events. It replaces the internal queue dispatcher, bar cursor,
cash ledger and matching logic. Use published windows in place of the
former internal CSV iterator.
For the package rename, see the [installation migration](publishing.md#project-identity).
For a new integration, start with the [strategy tutorial](extensions.md).
The reference `code_reference/` material is not included in this WSL checkout
and is not a runtime dependency.
This release is not a drop-in replacement for the book scripts: constructor
arguments and fill fields have changed where necessary. Core component roles,
the synchronous queue, four event types, and major method names are retained.
See the [README](../README.md) for installation and source-provenance status.

## Changes from the reference implementation

| Reference behavior | Current implementation and rationale |
| --- | --- |
| Core files duplicated across chapters | One shared implementation in `src/qfe_infra/` |
| `from event import ...` | Package-relative imports; install before running examples |
| Python 2 `__metaclass__` declarations | Python 3 abstract base classes and corrected signatures |
| `Backtest(csv_dir, ...)` | `Backtest(config, strategy=..., strat_params_dict=...)` |
| Hard-coded initialization | Frozen `BacktestConfig` validates paths, quantities, dates, and costs |
| Untimestamped `MARKET` | Explicit simulation timestamp; four event names retained |
| Orders without unique IDs | Deterministic per-run `order_id` values and lifecycle records |
| IB fees inside `FillEvent` | Execution calculates costs; fills carry `fill_price` and `commission` |
| No duplicate-fill distinction | Idempotency by `fill_id` and explicit conflict handling |
| Positional CSV column renaming | Named columns and explicit aliases; invalid inputs fail |
| Unassigned union and arbitrary padding | Intersection/strict alignment without fabricated bars |
| `start_date` used only as a label | Actual filtering, controlled warm-up, and `end_date` |
| Events after data exhaustion | `update_bars()` returns `False` without an extra event |
| Separate standard/HFT replay | HFT inherits shared replay; one portfolio implementation |
| Full historical DataFrames exposed | Bars published incrementally; `get_latest_*` returns copies, not a security sandbox |
| Fixed 100-share sizing, ignored strength | Configurable quantity, strength, lot size; exits use actual holdings |
| Signals immediately set `bought=True` | Fills update positions; notifications track pending orders |
| Same-close signal and fill | Close-time orders matched at the next shared bar's open |
| Portfolio ignores reported fill cost | Accounting uses reported `fill_price` |
| Current total resembles cash after buys | Equity is cash plus marked position value |
| Snapshots omit current-bar costs | Snapshot after opening fills and closing signal processing |
| No cash checks | Reserve on submission, revalidate at open, record rejection reasons |
| Unclear end-of-data orders | Cancel, release reservations, mark holdings without forced exits |
| Absolute drawdown and undefined duration | Relative drawdown from the initial equity baseline |
| First normalized equity is NaN | Explicit baseline of 1, excluded from Sharpe observations |
| Hard-coded annualization | Configurable `periods_per_year`; undefined Sharpe is `None` |
| Metrics formatted before calculation | Full-precision results; presentation separate from calculation |
| Overwritten `equity.csv` | Unique run directories, ledgers, snapshots, source-data hashes |
| Optimization mixed into strategies | `optimisation.py` creates fresh state for every parameter combination |

## Extension contracts

### Strategies

Subclass `Strategy`, accept `(bars, events, **params)`, and call the parent
initializer. Implement `calculate_signals(event)` and use `emit_signal()` for
`LONG`/`EXIT`. Consult `self.positions` and `self.pending_symbols` before
submitting another signal.
For a signed quantity use [emit_shares](native_replay.md#n4).
For a [batch of target weights](allocation.md#executing-a-batch), use
`emit_targets(weights)` once at the trading close. Custom portfolios must
handle `TargetWeightsEvent` in `update_signal` to support these strategies.

Fill and order callbacks update state only; they must not emit events. Call
`super()` when overriding them to preserve position and pending-order tracking.

### Data adapters

Implement the six abstract `DataHandler` methods and provide context used by
`Backtest` and `Portfolio`: `symbol_list`, `current_datetime`, `trading_enabled`,
`first_trading_datetime`, and `metadata`.

Each successful `update_bars()` emits exactly one `MarketEvent` and returns
`True`; exhaustion returns `False`. Timestamps must increase strictly, and every
symbol must represent the same timestamp in a replay step.
Union adapters must expose the observed symbol set as `observed` and implement
`open_blocker(symbol, direction)` and `close_blocker(symbol, direction)`. Return
an empty string when allowed or a reason to block. Opening checks may use
only information available at the open. See [union replay](universe.md#daily-union-replay).

Daily feeds with events publish `current_actions` on each bar as a mapping
from symbol to a decimal pair of cash per prior share and split factor.
Reset this mapping on every bar. Implement `get_adjusted_closes(symbol, N)`
for the built-in moving average. Custom portfolios must implement
`apply_corporate_actions(timestamp, actions)`. Execution adapters must yield
cancellations from `cancel_for_splits(timestamp, symbols)` before matching.
Strategies overriding `on_corporate_action(update)` should call the base method
to synchronize positions. This notification cannot submit orders.

### Offline data providers and storage (Unreleased)

`datasets/` prepares historical inputs; it does not replace `DataHandler`.
The Tiingo pipeline archives responses, normalizes them into `DailyBar` objects,
and calls `MarketStore.ingest()`. `export_snapshot()` queries the store and writes
the existing CSV contract. Replay does not contact a provider or database.

For a new provider, implement fetching and normalization into `DailyBar`, then
integrate an explicit ingestion workflow. There is no general provider base class
or automatic plugin discovery. Preserve provenance and define corporate-action
handling. Populate `DailyBar.div_cash` and `DailyBar.split_factor` explicitly
when the source reports these fields. The store cannot infer them from prices. Do not silently
substitute adjusted prices or fill missing sessions.

Reuse transactional ingestion instead of bypassing duplicate/conflict checks
with direct writes. Keep credentials out of labels and archives. Database commits
and filesystem archival are not one atomic transaction.

Add new ordered SQL files under `datasets/migrations/` for schema changes. Never
edit an applied migration, whose checksum is verified. The CLI creates the project
schema and tables, not database users or the database itself. See
[storage contracts](datasets.md) and [Tiingo behavior](tiingo.md).

### Execution handlers

Implement `ExecutionHandler`, including `estimate_price`, `calculate_commission`,
`execute_order`, `on_market`, and `cancel_pending`.
`on_market` yields one `FillEvent` or `OrderUpdate` at a time. `Backtest` applies
accounting before requesting the next result. Do not batch-generate all fills
against stale cash balances.

`OrderUpdate` is a synchronous lifecycle notification, not a fifth queued event.
Statuses are `SUBMITTED`, `FILLED`, `REJECTED`, and `CANCELLED`. Final order
state and notification history are both retained.

A live asynchronous order state machine requires these contracts to be
re-evaluated; the historical CSV loop is not a ready-made broker integration.

## Why some examples have not been migrated

The pairs strategy in `intraday_mr.py` requires short accounting, margin,
linked legs, negative hedge ratios, one-leg rejections, and sign-change rules.
Copying it into a long-only cash model would misrepresent its intent.

QDA and forecasting tools require consistent training/inference feature order,
sample boundaries, and model persistence. The original `create_lagged_series`
hard-coded paths and unused end-date boundary must not enter the production flow.
These belong to a future research layer; placeholder implementations are not included.

`ib_execution.py` has not been migrated into `src`. [Phase 22](paper.md) operates its own local
paper broker and has no external broker connection or live order route. The reference integration's legacy API,
variable errors, order IDs, partial fills, and account reconciliation require
separate work.
