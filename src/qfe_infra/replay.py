"""Independent long-only cash accounts sharing a validated bar calendar."""
from copy import copy
from dataclasses import dataclass, fields
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import platform
from queue import Queue

import numpy as np
import pandas as pd

from ._replay_abi import ABI, Inputs, Ledger, NativeReplay
from .backtest import Backtest
from .config import BacktestConfig
from .data import HistoricCSVDataHandler, HistoricCSVDataHandlerHFT
from .strategy import Strategy

# Terminal codes are indexed by submission. Opening risk failures use 16..20.
_REASON = {
    1: "", 2: "end_of_data: no future bar", 3: "split: prior share basis",
    4: "missing opening bar", 5: "missing closing bar", 6: "quantity violates lot_size",
    7: "short selling is not supported in cash-only v1",
    8: "insufficient cash to cover sell commission and reservations",
    9: "insufficient available cash at proposed execution price",
    10: "max_position_weight exceeded",
}
_CODE = {reason: code for code, reason in _REASON.items()}
_CODE["outside universe"] = 5  # Missing buy before the first observation.


def _source_digest():
    package = Path(__file__).parent
    digest = sha256()
    for name in ("replay", "_replay_abi", "backtest", "data", "event", "execution",
                 "portfolio", "config", "strategy", "universe/membership"):
        digest.update(sha256((package / (name + ".py")).read_bytes()).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class BatchResult:
    """Dense close ledgers. Price, fee and terminal status refer to the submission slot."""

    sessions: pd.DatetimeIndex
    symbols: tuple[str, ...]
    quantities: np.ndarray
    ledger: Ledger
    metadata: dict
    _first_observed: tuple[int, ...]

    def orders(self, account=0):
        """Expand one account's nonempty instructions with both decision and outcome times."""
        if type(account) is not int or not 0 <= account < len(self.quantities):
            raise ValueError("Unknown account index")
        changes = self.quantities[account]
        rows = []
        for t, s in zip(*np.nonzero(changes)):
            code = int(self.ledger.status[account, t, s])
            shares = int(changes[t, s])
            status = "FILLED" if code == 1 else "CANCELLED" if code in (2, 3, 4) else "REJECTED"
            later = code in (1, 3, 4) or code >= 16
            reason = _REASON[code - 10 if code >= 16 else code]
            if code == 5 and shares > 0 and t < self._first_observed[s]:
                reason = "outside universe"
            rows.append((self.sessions[t], self.symbols[s], shares, status, reason, self.sessions[t + later],
                         self.ledger.prices[account, t, s], self.ledger.fees[account, t, s]))
        return pd.DataFrame(rows, columns=["datetime", "symbol", "shares", "status", "reason",
                                           "updated_at", "fill_price", "commission"])


class _Schedule(Strategy):
    def __init__(self, bars, events, changes):
        super().__init__(bars, events, "fixed")
        self.changes = changes

    def calculate_signals(self, event):
        if self.bars.trading_enabled:
            row = self.changes[self.bars.bar_index - self.bars.config.warmup_bars - 1]
            for i in np.flatnonzero(row):
                self.emit_shares(self.symbol_list[i], int(row[i]))


class ReplayBatch:
    """Read once. Select a trusted native library explicitly or use Python Backtest."""

    def __init__(self, config: BacktestConfig, *, library=None):
        if config.heartbeat or config.max_turnover is not None or config.universe_changes is not None:
            raise ValueError("Batch replay does not support heartbeat, max_turnover or universe_changes")
        self._config = config
        self._native = NativeReplay(library) if library is not None else None
        feed_type = HistoricCSVDataHandlerHFT if config.data_format == "hft" else HistoricCSVDataHandler
        feed = self._source = feed_type(Queue(), config)
        start = config.warmup_bars
        self._days = feed._timeline[start:].copy(deep=True)
        self._times = self._days.as_unit("ns").asi8.copy()
        self._symbols = config.symbol_list
        self._digest = _source_digest()

        def matrix(key):
            return np.column_stack([feed._columns[s][key][start:] for s in self._symbols]).astype(float)

        self._open, self._close = matrix("open"), matrix("close")
        self._zero_volume = matrix("volume") == 0 if config.alignment == "union" else None
        self._first = tuple(0 for _ in self._symbols)
        if config.alignment == "union":
            membership = feed._close_masks[0][start:]
            self._first = tuple(int(np.argmax(col)) if col.any() else len(col) for col in membership.T)
        self._units = np.zeros(self._open.shape, dtype=np.int64)
        self._scale = np.ones_like(self._units)
        self._num = np.ones(self._open.shape, dtype=np.int64)
        self._den = self._num.copy()
        columns = {symbol: i for i, symbol in enumerate(self._symbols)}
        for index, actions in feed._actions.items():
            if index < start:
                continue
            for symbol, (cash, factor) in actions.items():
                slot = index - start, columns[symbol]
                ratio = Fraction(factor)
                if max(ratio.numerator, ratio.denominator) > np.iinfo(np.int64).max:
                    raise ValueError("Split ratio exceeds the batch integer range")
                self._num[slot], self._den[slot] = ratio.numerator, ratio.denominator
                credit = Fraction(cash)
                if credit.numerator > np.iinfo(np.int64).max or credit.denominator > 2**53:
                    raise ValueError("Cash dividend exceeds the batch integer range")
                self._units[slot], self._scale[slot] = credit.numerator, credit.denominator

    @property
    def sessions(self):
        return self._days.copy(deep=True)

    def _fresh_feed(self, events, config):
        # Published state is rebound by update_bars. No mutable session logs are shared.
        feed = copy(self._source)
        feed.events = events
        if config.alignment == "union":
            feed.session_records = []
        return feed

    def _python(self, quantities):
        result = Ledger.zeros(quantities.shape)
        days = {date: i for i, date in enumerate(self._days)}
        indices = {s: i for i, s in enumerate(self._symbols)}
        for a, changes in enumerate(quantities):
            engine = Backtest(self._config, data_handler=self._fresh_feed, strategy=_Schedule,
                              strat_params_dict={"changes": changes})
            engine._run_backtest()
            # Enforce the same exact integer range as the native division.
            for action in engine._action_records:
                credit = action["shares_before"] * Fraction(action["div_cash"])
                if credit.numerator > 2**53:
                    raise ValueError("Dividend credit overflow")
            book = engine.portfolio
            for t, snapshot in enumerate(book.all_holdings[1:]):
                result.cash[a, t] = snapshot["cash"]
                result.nav[a, t] = snapshot["total"]
                result.commission[a, t] = snapshot["commission"]
                result.reserved[a, t] = snapshot["reserved_cash"]
                result.positions[a, t] = [book.all_positions[t+1][s] for s in self._symbols]
            for key, end in book._orders.items():
                order = end.order
                slot = a, days[order.datetime], indices[order.symbol]
                code = _CODE[end.reason]
                if code >= 6 and end.datetime > order.datetime:
                    code += 10
                result.status[slot] = code
                if end.status == "FILLED":
                    fill = book._fills_by_id[f"fill-{key}"]
                    result.prices[slot] = fill.fill_price
                    result.fees[slot] = fill.commission
        return result

    def run(self, quantities: np.ndarray) -> BatchResult:
        """Replay signed int64 shares in (account, trading session, config symbol) order."""
        if (not isinstance(quantities, np.ndarray) or np.ma.isMaskedArray(quantities)
                or quantities.dtype != np.int64
                or quantities.ndim != 3 or quantities.shape[1:] != self._open.shape or not quantities.size):
            raise ValueError("Expected unmasked int64 quantities with shape (accounts, sessions, symbols)")
        signed = np.array(quantities, copy=True, order="C")
        if (signed == np.iinfo(np.int64).min).any():
            raise ValueError("Invalid signed quantity")
        if self._zero_volume is not None and np.any(signed[:, self._zero_volume]):
            raise ValueError("A union close with zero volume cannot accept a batch instruction")
        inputs = Inputs(self._config, self._times, self._open, self._close, self._units, self._scale,
                        self._num, self._den, signed)
        if self._native is None:
            inputs.layout()
            try:
                ledger = self._python(signed)
            except OverflowError as exc:
                raise ValueError("Account overflow") from exc
        else:
            ledger = self._native.run(inputs)
        for field in fields(ledger):
            array = getattr(ledger, field.name)
            if array.dtype == np.float64 and not np.isfinite(array).all():
                raise ValueError("Nonfinite ledger")
            array.flags.writeable = False
        signed.flags.writeable = False
        metadata = dict(backend="native" if self._native else "python",
                        abi=ABI if self._native else None,
                        library_sha256=self._native.sha256 if self._native else None,
                        source_sha256=self._digest, python=platform.python_version(),
                        numpy=np.__version__, pandas=pd.__version__, config=self._config.to_dict(),
                        sources={s: source["sha256"] for s, source in self._source.metadata["sources"].items()},
                        shape=signed.shape, quantities_sha256=sha256(signed.astype("<i8", copy=False)).hexdigest())
        return BatchResult(self.sessions, self._symbols, signed, ledger, metadata, self._first)
