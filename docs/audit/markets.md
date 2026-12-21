# Portfolios, execution and market models

[S8 audit](../model_audit.md) · [Model index and reproduction](../models/markets.md)

Keep a separate score for the allocator, the order and the account. The same
target can lead to different fills. A correct ledger can settle an unrealistic
execution assumption exactly. Historical prices below always feed simulations.

## Portfolio construction

### Factor scores and target orders

**Retain** the [eligible cross-section](../../src/qfe_infra/allocation/scoring.py)
and [lot planner](../../src/qfe_infra/allocation/rebalance.py). Projects choose
factor signs and weights. [Rotation tests](../../tests/test_target_execution.py)
prevent spending proceeds from a missing sale. The [turnover cap](../allocation.md)
applies at planning marks. Opening gaps can exceed it. Hold the close fixed,
permute target insertion order and vary one opening price. Require identical
planned lots and reconcile any turnover excess to executed quantities and prices.

### Covariance and constrained portfolios

**Extend** the [risk estimator](../../src/qfe_infra/risk/estimate.py) and
[optimizer](../../src/qfe_infra/risk/optimizer.py). Common dates can disappear
in wide panels. [SLSQP checks](../../tests/test_optimizer.py) cover binding caps.
An S8 synthetic probe exposed a feasible case with a nonfinite starting vector.
For A, B, C with diagonal variances 0.01, 0.02, 0.03 and sectors X, X, Y,
a 70% cap gives minimum variance weights 7/15, 7/30, 0.30. Keeping unused
category Z creates a zero denominator. Require the same solution under both
encodings before comparing [risk models](../risk.md).

### Strategy books and common shocks

**Validate** the [internal crossing rule](../../src/qfe_infra/accounts/sleeves.py)
under concentrated flow. Opposing requests cross at the open. The allocation
routine prorates external fills, while the replay requires unlimited volume.
[Exhaustive small cases](../../tests/test_strategy_books.py) check conservation
for partial fills. A [cent audit](../strategy_operation.md) covers selected
historical inputs. Repeat equal fractional claims across sessions, permute
sleeve labels and measure the cumulative rounding advantage of the first
sleeve. Check shares and fees after each allocation.

### Capacity under borrowing and execution constraints

**Defer** historical capacity estimates pending dated locates and execution
observations. The [square-root scenario](../../src/qfe_infra/accounts/capacity.py)
passed USD 50 million and failed USD 100 million for [AAPL and MSFT](../capacity.md)
under the central assumptions. The scarce borrow case passed USD 5 million
and failed USD 10 million. [Shortfall tests](../../tests/test_capacity.py) include
unfilled shares. Following [Zarinelli et al.](https://arxiv.org/abs/1412.2152),
compare size-only and duration/participation specifications on held-out parent
orders. Require observed borrowing availability for every short before reporting
a historical capacity bound.

## Trading and accounting

### Daily equities and corporate actions

**Retain** the [daily cash engine](../../src/qfe_infra/backtest.py) and optional
[fixed-order batch](../../src/qfe_infra/replay.py). [Action checks](../../tests/test_corporate_actions.py)
cover split cancellations and dividends on prior shares. [Python and C++](../native_replay.md)
agreed on a 12-stock historical run with 48,283 fills. Dense rebalances can
require quadratic risk checks. Sweep universe size at fixed turnover density,
measure peak memory and total time, and require [order parity](../../tests/test_native_account.py)
through the first rejected order. Adaptive strategies stay in Python.

### Futures clearing and roll

**Validate** [dated settlements](../../src/qfe_infra/futures.py) and the
[variation ledger](../../src/qfe_infra/accounts/clearing.py) on an independently
specified contract calendar. The [synthetic roll](../backtesting.md#futures-account)
finishes at USD 15,209 with no profit from the ten-point expiry gap.
[Revisions](../../tests/test_clearing.py) post when visible. Replay a holiday
roll with a corrected settlement after expiry and compare every day's variation,
fees and earmarks to an independent statement. Exclude spread credits under
the current gross margin rule.

### Margin loans and forced liquidation

**Extend** the [equity account](../../src/qfe_infra/accounts/equity.py) with
dated financing terms for historical studies. One constant house policy
applies actual days over 365 to debit and borrow charges. [Weekend tests](../../tests/test_margin_account.py)
exercise a USD 874.70 deficit and delayed cover. The [example](../backtesting.md#equity-margin-account)
excludes corporate actions. Announce a rate change during a weekend and a
recall on Monday. Check effective-day charges independently and require
prior statements to stay unchanged.

### Partial fills and linked orders

**Retain** the [order group](../../src/qfe_infra/accounts/groups.py)
and [amendment logic](../../src/qfe_infra/accounts/equity.py) for exogenous
opening capacity. [Failed pairs](../../tests/test_paired_orders.py) expose
leg risk. The [synthetic comparison](../backtesting.md#paired-and-linked-orders)
leaves USD 60 unmatched in concurrent mode and USD 100 in linked mode.
Enumerate capacity splits around a quantity amendment and peer cancellation.
Rebuild exposure and cumulative fees from fills, requiring prior executions
to survive every revision.

## Market microstructure

### Feed integrity and displayed depth

**Retain** the [sequence tracker](../../src/qfe_infra/ticks.py) and
[depth replay](../../src/qfe_infra/microstructure/book.py) on normalized
messages. [Native parity](../../tests/test_ticks.py) covers packed headers.
[Queue checks](../../tests/test_book_replay.py) compare order-level and
aggregated images. [Scanner timings](../ticks.md) exclude reconstruction.
Before adopting a venue adapter, inject a missing packet on one channel,
deliver a stale retransmission and require only a covering snapshot to restore
that book. Check other channels independently.

### Trade signs and spreads

**Validate** the [SIP midpoint classifier](../../src/qfe_infra/microstructure/spreads.py)
against labeled trades. [Tests](../../tests/test_taq_spreads.py) verify quote
timing and the exact spread identity. In the [single-day TAQ sample](../taq_spreads.md),
excluding AA moved the five-minute realized spread from +0.715 to −0.285 bp.
Freeze quote filters and compare inferred signs with observed aggressors across
days, reporting midpoint exclusions and errors by quote age. Cancellation
matching uses subsequent records and belongs in retrospective analysis.

### Queue priority and liquidity feedback

**Validate** [FIFO matching](../../src/qfe_infra/microstructure/venue.py)
separately from [behavioral feedback](../../src/qfe_infra/microstructure/interactive.py).
[Differential tests](../../tests/test_venue_differential.py) check priority,
partial fills and delayed receipts. On [32 synthetic paths](../interactive.md),
adaptation saved the buyer 2.625 ticks on average under guaranteed terminal
liquidity. Remove that guarantee, vary replenishment timing and score both
buyers on common shocks. Include residual inventory at one fixed deadline
to detect apparent savings from underfilling.

### Finite populations and price impact

**Reference only** for finite-player equilibrium claims. The [ten-trader model](../../src/qfe_infra/microstructure/population.py)
executes continuous quantities in full over 16 steps. [Deviation tests](../../tests/test_population.py)
find positive gains against copied mean field schedules. The [paired study](../population.md)
also leaves the sign of the adaptive advantage uncertain. Before claiming
equilibrium, solve a small simultaneous game and bound the largest unilateral
gain using independently recomputed marked wealth and inventory penalties.

## Paper operations

### Acknowledgments and account reconciliation

**Retain** [query-before-retry](../../src/qfe_infra/paper/operations.py)
and [independent reconciliation](../../tests/test_account_integrity.py).
The [three-stock comparison](../account_integrity.md) covers 753 historical
sessions with simulated reports. The [lost-reply exercise](../paper.md)
uses a local broker. Interrupt a partial execution after acknowledgment and
before persistence, then replay a duplicate receipt. Check each intermediate
balance, one fee per fill and zero resubmissions while broker state is unknown.

### Scheduled supervision and recovery

**Validate** [supervision](../../src/qfe_infra/paper/account.py) and
[restoration](../../src/qfe_infra/paper/recovery.py) within one trusted host.
[Outage tests](../../tests/test_paper_supervision.py) preserve eight shares
after two fills and two cancellations in the [eight-day drill](../paper_supervision.md).
Recovery depends on an independently retained latest checksum. Interrupt a
backup between account activity and checksum publication. Require stale
recovery to fail closed and a current restoration to preserve assets without
reviving grants. [External confirmation](../external_paper.md) has fixture
coverage only.
