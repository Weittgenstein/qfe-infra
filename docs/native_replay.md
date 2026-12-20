# Bar replay and the native cash account

## N1

The S6 baseline is `1fe9f75`. [Contract tests](../tests/test_bar_contract.py)
exercise the injectable Python strategy and execution generator. They observe
the published warmup prefix, FIFO submissions, split cancellations, dividend
credit, fill and status callbacks, cash reservations, closing NAV and release
of the last reservation without a synthetic session. Additional checks cover
[opening weight limits](backtesting.md#opening-position-limits) using an
independent Decimal ledger.

Keep the CSV validation rules and public events. Replace the row iterator,
queue dispatch, component wiring, matching, risk and account mutations. Keep
the daily cash account separate from margin, derivatives, paper trading and
exchange message replay. A fixed signed share instruction at a close can be
simulated in bulk. A policy reacting to fills needs the Python callback path.

Run from a checkout. The second command requires the local three-stock snapshot.

```bash
python -m examples.benchmark_bars --profile
python -m examples.benchmark_bars --profile --snapshot "$snapshot"
```

On an AMD Ryzen AI 9 HX 370 under WSL, Python 3.12.3, NumPy 2.5.3 and
pandas 3.0.6, one warmup preceded nine timed runs per dataset. These are
milliseconds, with separate medians for each stage and the whole call.
Fixture loading for the schedule, digest checks and disk export are outside
the timer. Initialization includes CSV reading and validation. The strategies
rebalance every fifth close with 50 bps adverse slippage.

| S6 input | Orders / fills | Init | Loop | Report | Total | Total p95 | Ledger SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Synthetic, 12 stocks × 300 bars | 507 / 507 | 46.12 | 218.71 | 7.71 | 274.48 | 302.09 | `3c2492bed6c3dd12` |
| Historical, three stocks × 753 sessions, 2022–24 | 426 / 416 | 21.78 | 206.96 | 8.30 | 236.95 | 263.73 | `ccc8784d78598aed` |

One additional historical profile spent 240 ms in bar publication and
157 ms in 7,618 scalar reads over a profiled 567 ms run. Scalar reads
copied whole pandas rows. Optimize that path before attributing any speedup
to native execution. The digest covers CSV serializations of nine result
tables under these dependencies. These are replay checks on selected inputs.

## N2

Build from source on Linux using CMake 3.20+ and a C++20 compiler.

```bash
cmake -S native -B build/n -DCMAKE_BUILD_TYPE=Release
cmake --build build/n --parallel
ctest --test-dir build/n --output-on-failure
```

[ABI v2](../native/replay.h) uses synchronous row-major NumPy buffers in
native byte order. UTC nanoseconds have shape `(sessions,)`. Quotes, reduced cash
dividend fractions and split fractions have shape `(sessions, symbols)`.
Signed share instructions have shape `(accounts, sessions, symbols)`.
The Python binding checks alignment, shape and dtype before passing addresses.
The C++ side checks sizes, values and time order. Direct C callers must supply
the stated lengths and keep the arrays alive and unmodified during each call.

Load only a trusted local build. The Linux loader uses a private temporary
copy to bind the reported SHA-256 to the loaded bytes even after an in-place
rebuild. Batch objects share one validated handle per binary digest within
a process. Run state and output buffers are private to each invocation. The default Python workflow does not load or build a library.
The source package includes both C++ kernels. Wheels contain Python bindings
and require a separate library for optional acceleration.

On the N1 machine the initial v1 prototype (GCC 13.3 Release, fast math and
contraction disabled) took 8.16 µs per validation at one session and
25.21 µs at 300 sessions
(12 symbols, 16 accounts, constant prices, no actions or orders, median
of seven groups of 500 calls including Python layout checks). Batch the
whole horizon to amortize interface costs. These timings exclude simulation.

## N3

The [CSV adapter](../src/qfe_infra/data.py) prepares columns on the
aligned calendar and publishes one prefix at a time. Scalar reads index a
column directly. Windows and returned rows are independent copies.
`latest_symbol_data` materializes a snapshot on request. The undocumented
`symbol_data` iterator over future rows was removed. Python extensions
remain trusted code with access to their own process and files.

The [session driver](../src/qfe_infra/backtest.py) consumes the market
event, applies opening actions, books each execution before resuming the
matcher, and drains fixed batches of signals then orders at the close.
Notifications cannot add or remove queue items. A strategy cannot inject
a nested market event. The close snapshot follows order submission.
The HFT CSV adapter still uses the same phases for intraday bars.

The two N1 ledger digests matched in full under the same environment and
nine-repeat protocol. No native library participated.

| Input | Init ms | Loop ms | Report ms | Total ms | Total p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 42.40 | 33.85 | 6.13 | 82.19 | 99.76 |
| Historical | 22.32 | 42.37 | 7.66 | 72.61 | 95.59 |

One intentional correction concerns gaps in a union calendar. A published
split or dividend now adjusts every earlier observed close in the requested
window, including the observation immediately before a missing session.
The missing price stays missing. See the [gap and cutoff tests](../tests/test_bar_cursor.py).

## N4

The Python [account](../src/qfe_infra/portfolio.py) keeps each order's
latest immutable update and a separate index of active symbols. An update
must identify the submitted order before it can release cash. The
[matcher](../src/qfe_infra/execution.py) produces one outcome at a time.
Existing directional and target strategies retain their sizing rules.
A Python strategy can also call `self.emit_shares(symbol, change)` during
a trading close. Use a nonzero signed integer. A positive value can add
to a position, a negative value can sell part of it. One active order per
symbol is allowed. Turnover-constrained rebalances require target weights.

The [C++ account](../native/replay.cpp) checks fixed signed instructions
in symbol order and reserves funded purchases at the close. At the next
open it credits dividends on prior shares, applies exact split ratios,
cancels split orders and checks the remaining orders sequentially. Slippage
changes cash. NAV always uses the same opening marks during that sequence.
A missing bar permits carry valuation only. A market order fills in full
or terminates. The last close releases all remaining reservations.

[Independent checks](../tests/test_native_account.py) cover funding, sell fees,
common marks after a partial sale, a split releasing cash for an earlier order,
gaps, odd-lot exits, fractional shares, overflow and signed callback parity.
The S5 historical [Decimal check](../examples/open_limits.py) still produced
422 and 416 fills at 0 and 50 bps with maximum absolute cash or NAV error
below USD 4.52e-10. Both complete N1 table digests were unchanged.

## N5

Use [ReplayBatch](../src/qfe_infra/replay.py) to compare fixed trade
instructions across accounts with the same prices, settings and capital.
The following example runs from a checkout after the [N2 build](#n2).
Omit `library` to run the same API using Python only.

```python
import numpy as np
from qfe_infra import BacktestConfig
from qfe_infra.replay import ReplayBatch

cfg = BacktestConfig("examples/data", ("DEMO",))
batch = ReplayBatch(cfg, library="build/n/libqfe_replay.so")
changes = np.zeros((2, len(batch.sessions), len(cfg.symbol_list)), dtype=np.int64)
changes[:, 0, 0] = [100, 50]
result = batch.run(changes)
np.testing.assert_allclose(result.ledger.nav[:, -1], [100798.70, 100398.70])
print(result.orders(account=0))
print(result.metadata)
```

- Size the instruction array by account, trading session **after warmup**
  and symbol in configuration order. Each nonzero entry requests a change
  at that close. There is no automatic sale priority. Each account starts
  flat, funds its own trades and has no market impact on other accounts.
  The caller must construct instructions with information available then.
- `result.orders(i)` reports the decision time, terminal time, signed shares,
  status, reason, fill price and commission. The dense `ledger.status`,
  `prices` and `fees` use the **decision** slot. A zero status means no order.
  Only filled orders have execution values. Use `updated_at` to date a fill.
  Never use terminal statuses as decision-time features.
- `positions` uses the same three axes. `cash`, `nav`, cumulative `commission`
  and `reserved` are account × session closing values without a synthetic
  initial row. Arrays are returned read-only. Keep the original inputs with
  the metadata, including dimensions, cost settings, CSV hashes, versions,
  replay source digest, signed instruction digest and any library digest.
- Use [Backtest](backtesting.md) for strategies that react to fills, target
  sizing, custom components, instrument validation or dynamic eligibility.
  Batch replay rejects heartbeat delays, explicit turnover limits, universe
  changes and new union close instructions on observed zero-volume bars.
  Volume at the close cannot cancel a fill at that morning's open.
  Orders, positions and reduced split fractions must fit signed 64-bit
  integers. A fractional split or native arithmetic overflow aborts the run.
  ABI v2 represents each dividend as a reduced fraction. The numerator
  and denominator of the reduced total credit must each fit the exact
  binary64 integer range through 2^53. This permits a single rounding
  of the credit. Neither backend accepts masked quantity arrays.

## N6

Keep bar scheduling and exchange matching separate. In the [controlled
venue comparison](replay_clocks.md), changing FIFO order moves two lots
between sellers while preserving every bar, price level and trade size.
Local snapshots, feed recovery and execution reports require separate clocks.
The shared practices are deterministic ordering, point-in-time checks,
explicit buffer ownership and independent ledger tests.

## N7

### Correctness checks

The [randomized comparisons](../tests/test_replay_differential.py) use eight
seeds, four independent accounts each, four symbols, gaps, warmup, dividends,
splits, changing lot sizes and slippage. Compare every ledger field and
order, then cut off the inputs and compare the prefix again. An order
accepted on the last visible close can change from pending to cancelled
at a cutoff, so its terminal values and released funds depend on the horizon.

One boundary test holds 200 million shares through a USD 1.13 dividend.
Multiplying by an already rounded binary64 rate left cash one floating-point
step below USD 226 million. This was enough to reject the next purchase.
[ABI v2](../native/replay.h) reduces the fraction before multiplication,
checks integer bounds and rounds only once. Both accounts now fund that
purchase. Rebuild the library if using the earlier prototype.

For details of the earlier implementation and comparison scope see
[source provenance](publishing.md#daily-engine-comparison). For current
test coverage, historical cross-checks and packaging see the
[validation record](validation.md#native-bar-replay).

### Reproduce the comparison

After the [Release build](#n2), run the following in the activated environment.
The historical commands require the research extra and matching local
[historical exports](history_pilot.md#daily).

```bash
library=build/n/libqfe_replay.so
python -m examples.benchmark_replay --library "$library" --accounts 1
python -m examples.benchmark_replay --library "$library"
python -m examples.benchmark_replay --library "$library" --every 1
python -m examples.benchmark_replay --library "$library" --snapshot "$snapshot"
```

The [benchmark](../examples/benchmark_replay.py) alternates the backend
order and drops one warmup per backend. Fixed orders alternate between
buying and selling one to seven shares with account-specific offsets.
The starting balance is USD 100,000, the cap is 40%, slippage is 50 bps
and the commission is USD 0.013 per share with a USD 1.30 minimum.
`prepared_ms` covers the public `run` call including input copy, layout
checks, simulation, dense outputs, fingerprints and result validation.
Total time adds CSV parsing, alignment, conversion, source hashing and
library selection. The process can reuse the loaded image after warmup.
Fixture generation, snapshot verification, backend comparison, Decimal
audit and tabular expansion are outside the timers.

### Results and adoption

Measured at `7de56a2` under the [N1 environment](#n1), GCC 13.3 Release
(`-O3 -DNDEBUG -fno-fast-math -ffp-contract=off`), ABI 2, library SHA-256
prefix `3f318ba89b60`. One process submitted a batch to a single-threaded
kernel. Each row uses nine timed runs per backend, with medians and a
descriptive p95 in milliseconds. Throughput counts account × session ×
symbol cells per second, including zeros, using the median total.
The speedup divides Python total by native total. It includes the cost
of Python events and callbacks on the default path.

| Input | Fills | Python prepared | C++ prepared | Python total | C++ total | Python p95 | C++ p95 | Speedup | Cells/s Python / C++ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic, 1 account | 720 | 49.55 | 0.39 | 212.28 | 157.10 | 260.90 | 170.31 | 1.35× | 16959 / 22915 |
| Synthetic, 8 accounts | 5748 | 484.52 | 0.88 | 637.32 | 155.48 | 767.33 | 229.36 | 4.10× | 45189 / 185229 |
| Synthetic, 8 accounts, daily | 28704 | 2203.80 | 1.61 | 2357.14 | 163.43 | 2580.41 | 254.42 | 14.42× | 12218 / 176223 |
| Historical, 3 stocks | 3610 | 462.20 | 0.68 | 519.65 | 59.67 | 531.25 | 61.06 | 8.71× | 34777 / 302871 |
| Historical, XNAS 12 | 48283 | 4982.28 | 6.01 | 5310.33 | 324.28 | 5592.59 | 463.97 | 16.38× | 45484 / 744831 |
| Historical, XNYS 7 | 28168 | 3165.06 | 3.42 | 3364.98 | 198.36 | 3506.70 | 328.01 | 16.96× | 41871 / 710296 |

Synthetic rows use 300 sessions and 12 stocks. Historical rows use eight
accounts, with 753 sessions for the three stocks and 2,516 for the two
larger snapshots. The instruction interval is five sessions except in
the daily row. All status and position cells matched exactly. The maximum
absolute difference across numeric ledger fields was zero. Conditional
on the recorded fills, an independent Decimal reconstruction for the
first account in each row differed by less than USD 7.61e-10. The
[decision checks](../tests/test_native_account.py) test acceptance
and rejection separately.

The dense ledger takes 25 bytes per cell plus 32 bytes per account-session,
excluding array headers and inputs. The 12-stock historical result used
6,682,496 bytes. Separate single-run processes including Python and the
verified panel reached 179,368 KiB and 147,684 KiB peak RSS respectively
(Python, native). The C++ working state is linear in symbol count. Each
risk check can re-sum the symbols to preserve ordering and precision.
A dense rebalance can therefore take quadratic work in the number of symbols.

Keep the native backend opt-in for repeated fixed instructions. Input
preparation dominates small runs. Keep Python for feedback policies, custom
strategies and the default installation. These timings are sensitive to host
load. A final rerun of the N1 callbacks alone took 214.41 ms synthetic and
127.53 ms historical with unchanged digests. Compare the two paths within
each row here. The N1 and N3 strategies have different semantics from these
fixed orders. No throughput claim applies to exchange matching or live trading.
