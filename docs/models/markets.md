# Portfolios, execution and market models

[Model index](../models.md) · [Workflows](../workflows.md)

- [Which weights survive costs and funding limits?](#portfolio-construction)
- [How are orders, margin and cash reconciled?](#trading-and-accounting)
- [How do queues and other traders respond?](#market-microstructure)
- [What survives a process or data loss?](#paper-operations)

Follow a target from a decision at the close to an executed position and a
reconciled balance. The daily cash engine, margin ledger, continuous auction
and paper accounts use different fill rules. Match those rules before comparing
costs. Run linked scripts with Python from an [activated checkout](../getting_started.md).
For historical results, supply the indicated [local archives](../history_pilot.md).
Execution remains simulated even when the inputs are real prices.

## Portfolio construction

### Factor scores and target orders

[Scoring](../../src/qfe_infra/allocation/scoring.py) standardizes eligible
stocks within each close. Supply dated membership, factor directions and a
cash reserve. The [planner](../../src/qfe_infra/allocation/rebalance.py)
rounds to lots, sells first and caps planned turnover. A zero weight requests
an exit. Omitting a symbol leaves its position alone.

**Synthetic.** [Replay the top two](../../examples/replay_targets.py) with
`python examples/replay_targets.py --dynamic --compare --max-turnover 0.25`.
Compare [requested, planned and filled turnover](../allocation.md#turnover-limits-and-execution-costs).
Opening gaps can push realized turnover above 25%. The [rotation tests](../../tests/test_target_execution.py)
check that an unfilled sale cannot fund the next buy.

### Covariance and constrained portfolios

[Risk estimation](../../src/qfe_infra/risk/estimate.py) uses common valid
close returns. The example uses 60 sessions, at least 40 observations and
10% diagonal shrinkage. [Minimum variance, risk parity and mean–variance](../../src/qfe_infra/risk/optimizer.py)
share constraints. Only the last uses forecast magnitudes. Supply historical
sector membership for sector caps on private data.

**Synthetic.** Run the [six-account study](../../README.md#six-account-study)
with [compare_models.py](../../examples/compare_models.py). All six covered
[118 sessions](../validation.md#s3-installation-and-examples).
[Attribution tests](../../tests/test_risk_replay.py) reconcile stock contributions
to realized volatility. [Target risk](../risk.md#10g-六账户比较和事后归因)
can differ after rounding, fees and missed trades.

### Strategy books and common shocks

Trend, reversal and low-volatility [books](../../src/qfe_infra/accounts/sleeves.py)
cross opposite orders internally at the next open. Only net trades incur
commission. [Fixed and minimum-variance budgets](../strategy_books.md)
use a 45% exposure target. The [stress study](../../src/qfe_infra/accounts/strategy_operation.py)
compares fixed budgets with constrained risk parity and exposure cuts.

**Synthetic and historical.** Run [strategy_books.py](../../examples/strategy_books.py)
and [strategy_operation.py](../../examples/strategy_operation.py). The latter
accepts a complete 2018 AMD and AMZN snapshot with `--snapshot`. [Independent checks](../strategy_operation.md#独立复核)
matched 6,616 net and 19,848 strategy daily records to the cent across both
datasets. [Injected drops and missing opens](../../tests/test_strategy_operation.py)
test alarms under specified shocks. They give no estimate of outage frequency.

### Capacity under borrowing and execution constraints

The [capacity study](../../src/qfe_infra/accounts/capacity.py) buys the
five-session loser and shorts the winner. A square-root impact rule uses
order size relative to trailing 20-session average volume. Supply raw bars
and dated stock loan quantities and rates for the historical borrowing case.

**Synthetic and historical.** Run [capacity.py](../../examples/capacity.py)
with the [archived inputs](../capacity.md#离线复现) and inspect the
[scenario grid](../capacity.md#容量边界和实测). On 2019 AAPL and MSFT
prices the central scenario passed at USD 50 million and failed at 100 million.
The [shortfall audit](../../tests/test_capacity.py) includes unfilled shares.
Actual loan terms were missing, so historical capacity remains unknown.

## Trading and accounting

### Daily equities and corporate actions

The [cash engine](../../src/qfe_infra/backtest.py) takes raw USD bars,
dividends and split factors. Signals at the close can fill at a later open
with configured adverse slippage and commission. [Action tests](../../tests/test_corporate_actions.py)
check the event order.

**Synthetic and historical.** Run [python -m examples.account_parity](../../examples/account_parity.py)
with optional `--snapshot`.
The [five-session check](../backtesting.md#daily-stock-parity) uses cent prices,
full funding, zero slippage and no actions. [Six historical fills](../validation.md#december-14) matched
the [second ledger](../../tests/test_paired_orders.py). Separate [synthetic tests](../../tests/test_target_execution.py)
check the [position limit](../backtesting.md#account-and-cost-assumptions) after
a buy or partial sale at the same open, including slippage and fees.

### Futures clearing and roll

[Expiry-specific inputs](../../src/qfe_infra/futures.py) require trading
sessions, contract terms, dated settlements and margin schedules.
[Clearing](../../src/qfe_infra/accounts/clearing.py) banks variation against
the previous settlement and records corrections when visible. The account
earmarks initial margin in cash. Each roll leg has its own execution price.

**Synthetic.** Run [python -m examples.futures_account](../../examples/futures_account.py).
The [two-contract roll](../backtesting.md#futures-account) ends at USD 15,209
after USD 16 in fees. The ten-point cross-expiry gap earns nothing.
[Reconciliation](../../tests/test_clearing.py) checks statement amounts in
cents. No exchange-specific spread margin offsets are assumed.

### Margin loans and forced liquidation

The [equity margin ledger](../../src/qfe_infra/accounts/equity.py) requires
session quotes in whole cents, stock loan limits and a house policy.
Debit and borrow charges accrue separately by actual days over 365.
A maintenance breach triggers liquidation at subsequent available opens.

**Synthetic.** Run [python -m examples.margin_account](../../examples/margin_account.py)
with 50% initial and 30% maintenance requirements.
The [weekend stress case](../backtesting.md#equity-margin-account) produces
a USD 874.70 shortfall and final NAV of USD 3,150.95 after a delayed cover.
[Tests](../../tests/test_margin_account.py) check financing and liquidation.
The policy excludes dividends and splits and models no particular broker.

### Partial fills and linked orders

Supply exogenous opening capacity to slice an order. Amendments preserve past
fills and cumulative fees. A [paired order](../../src/qfe_infra/accounts/groups.py)
can fill both legs at one open. A linked child waits until the parent's full
execution and another close decision.

**Synthetic.** Run [python -m examples.order_replay](../../examples/order_replay.py)
to check [three fills and a cancellation](../../tests/test_order_replay.py).
Then run [python -m examples.paired_orders](../../examples/paired_orders.py).
The [failed hedge](../backtesting.md#paired-and-linked-orders) leaves USD 60
of unmatched exposure in concurrent mode and USD 100 in linked mode.
[Group checks](../../tests/test_paired_orders.py) preserve executed shares.
Neither mode guarantees atomic execution.

## Market microstructure

### Feed integrity and displayed depth

[Sequence checks](../../src/qfe_infra/ticks.py) track venue and channel in
receive order. Supply normalized messages on synchronized clocks.
[Book replay](../../src/qfe_infra/microstructure/book.py) reconstructs L1
quotes, L2 price levels or L3 queues. Gaps invalidate depth and order-flow
history until a covering snapshot arrives.

**Synthetic.** In [book_replay.py](../../examples/book_replay.py), late
message 8 cannot repair the gap before snapshot 10. [Differential tests](../../tests/test_book_replay.py)
compare [queues with aggregated depth](../book_replay.md#订单流特征).
[tick_benchmark.py](../../examples/tick_benchmark.py) compares Python with
an optional [C++20 scanner](../../native/ticks.cpp). Its [timings](../ticks.md#固定输入基准与决策)
cover headers alone.

### Trade signs and spreads

[Spread decomposition](../../src/qfe_infra/microstructure/spreads.py)
infers direction from transaction price relative to the strictly earlier
national best bid and offer midpoint. The main comparison uses a five-minute
horizon and a 60-second quote age limit.

**Historical.** Give [taq_spreads.py](../../examples/taq_spreads.py) the
verified [July 1, 2026 TAQ sample](../taq_sample.md). The trade-weighted
[realized spread](../taq_spreads.md#度量与结果) fell from +0.715 to −0.285 bp
when AA was excluded. [Tests](../../tests/test_taq_spreads.py) check quote
timing and the spread identity. A single day of consolidated quotes cannot
identify causal impact or venue queue positions.

### Queue priority and liquidity feedback

The [FIFO auction](../../src/qfe_infra/microstructure/venue.py) separates
order arrival, public updates and private receipts. Specify latency, tick
fees and replenishment rules. [Reactive buyers](../../src/qfe_infra/microstructure/interactive.py)
act on delayed visible depth. Rebuild the market for each alternative policy.

**Synthetic.** Run [venue.py](../../examples/venue.py) for a cancellation
race and [interactive_markets.py](../../examples/interactive_markets.py)
with `--study book`. Across [32 paired paths](../interactive.md#订单簿反馈),
adaptation saved the buyer 2.625 ticks on average and cost the outside
buyer 16.875 more. [Independent queue checks](../../tests/test_venue_differential.py)
verify matching. Arrival order and replenishment are assumed.

### Finite populations and price impact

Ten traders in the [population model](../../src/qfe_infra/microstructure/population.py)
execute continuous quantities over 16 steps. Fixed schedules use the
[mean field benchmark](../crowding.md). Adaptive traders observe external
flow and replan with fixed persistence of 0.65. Supply impact assumptions
and inventory penalties. All trades fill.

**Synthetic.** Run [interactive_markets.py](../../examples/interactive_markets.py)
with `--study population`. Across [32 paired paths](../population.md),
adaptive minus fixed mean loss was about −0.000254 USD per trader with
standard error 0.000681. [Deviation tests](../../tests/test_population.py)
show that an individual can improve on the copied schedule. A finite-player
equilibrium remains unsolved.

## Paper operations

### Acknowledgments and account reconciliation

The [local broker workflow](../../src/qfe_infra/paper/operations.py)
queries uncertain submissions before retrying. The [lost-reply drill](../paper.md#可复现的进程演练)
recovers six synthetic fills and USD 20.42 in fees. The
[persistent study](../../src/qfe_infra/paper/study.py) compares the daily
engine, paper ledger and a separate decimal calculation.

**Synthetic and historical.** Run [account_integrity.py](../../examples/account_integrity.py)
with [a format 2 snapshot](../account_integrity.md#重放). The [2022–24 comparison](../account_integrity.md#本地历史结果)
covered 753 sessions and 25 corporate actions. [Checks](../../tests/test_account_integrity.py)
compare daily cash, holdings and NAV. Three selected survivors and simulated
delivery limit conclusions to accounting consistency.

### Scheduled supervision and recovery

[Supervision](../../src/qfe_infra/paper/account.py) checks grant expiry
and missed intervals. [Restoration](../../src/qfe_infra/paper/recovery.py)
requires a trusted backup and independently retained latest checksum.
Existing authorizations and working orders are revoked on recovery.

**Synthetic and historical.** Run [paper_supervision.py](../../examples/paper_supervision.py)
with optional `--snapshot`. In the [eight-day drill](../paper_supervision.md#八日复现)
both inputs yielded two fills, two cancellations and eight shares remaining.
[Recovery tests](../../tests/test_paper_supervision.py) cover an outage and
loss of the local database. The [external paper adapter](../external_paper.md)
is read-only and has only fixture-based verification. No live orders were sent.
