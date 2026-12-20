"""Align source columns once and publish one session at a time."""

from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO
from queue import Queue

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .event import MarketEvent


def read_symbol_csv(path, symbol, *, data_format="standard"):
    """Validate one unaligned file and hash the exact bytes parsed."""
    raw = path.read_bytes()
    headers = pd.read_csv(BytesIO(raw), nrows=0).columns
    aliases = {"date": "datetime", "timestamp": "datetime", "adjusted_close": "adj_close",
               "divcash": "div_cash", "splitfactor": "split_factor"}
    columns = [str(c).strip().lower().replace(" ", "_") for c in headers]
    columns = [aliases.get(c, c) for c in columns]
    if len(set(columns)) != len(columns):
        raise ValueError(f"{symbol}: duplicate normalized column names")
    # Avoid a float round trip for split ratios and cash amounts.
    action_columns = {"div_cash", "split_factor"}
    types = {name: str for name, column in zip(headers, columns) if column in action_columns}
    frame = pd.read_csv(BytesIO(raw), dtype=types)
    frame.columns = columns
    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{symbol}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{symbol}: empty CSV")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="raise")
    if frame["datetime"].isna().any() or frame["datetime"].duplicated().any():
        raise ValueError(f"{symbol}: missing or duplicate timestamps")
    frame = frame.set_index("datetime").sort_index()
    numeric = [c for c in ("open", "high", "low", "close", "volume", "adj_close") if c in frame]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"{symbol}: nonfinite market values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame.volume < 0).any():
        raise ValueError(f"{symbol}: prices must be positive and volume nonnegative")
    if "adj_close" in frame and (frame.adj_close <= 0).any():
        raise ValueError(f"{symbol}: adj_close must be positive")
    if ((frame.high < frame[["open", "close", "low"]].max(axis=1)) |
            (frame.low > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError(f"{symbol}: inconsistent OHLC values")
    if action_columns.intersection(frame.columns):
        if not action_columns.issubset(frame.columns):
            raise ValueError(f"{symbol}: require both div_cash and split_factor")
        if data_format != "standard" or not frame.index.equals(frame.index.normalize()):
            raise ValueError("Corporate actions require daily UTC-midnight session labels")
        for field in action_columns:
            try:
                values = frame[field].map(Decimal)
            except (InvalidOperation, TypeError, ValueError):
                raise ValueError(f"{symbol}: invalid {field}") from None
            if any(not x.is_finite() or x < 0 or x >= Decimal("1e20")
                   or x.as_tuple().exponent < -12 or (field == "split_factor" and not x)
                   for x in values):
                raise ValueError(f"{symbol}: invalid {field}")
            frame[field] = values
    return frame, sha256(raw).hexdigest()


class DataHandler(ABC):
    @abstractmethod
    def update_bars(self) -> bool: ...

    @abstractmethod
    def get_latest_bar(self, symbol): ...

    @abstractmethod
    def get_latest_bars(self, symbol, N=1): ...

    @abstractmethod
    def get_latest_bar_datetime(self, symbol): ...

    @abstractmethod
    def get_latest_bar_value(self, symbol, val_type): ...

    @abstractmethod
    def get_latest_bars_values(self, symbol, val_type, N=1): ...


class HistoricCSVDataHandler(DataHandler):
    """Named columns, UTC timestamps, raw OHLC. No positional guessing or padding."""

    def __init__(self, events: Queue, config: BacktestConfig):
        self.events = events
        self.config = config
        self.symbol_list = config.symbol_list
        self.continue_backtest = True
        self._published = 0
        self.current_datetime = None
        self.trading_enabled = False
        self.metadata = {"alignment": config.alignment, "sources": {}}
        self._prepare({s: self._read_symbol(s) for s in self.symbol_list})

    def _read_symbol(self, symbol):
        path = self.config.csv_dir / f"{symbol}.csv"
        frame, digest = read_symbol_csv(path, symbol, data_format=self.config.data_format)
        if self.config.end_date is not None:
            frame = frame.loc[frame.index <= self.config.end_date]
        self.metadata["sources"][symbol] = {
            "path": str(path), "sha256": digest, "rows_before_alignment": len(frame)
        }
        return frame

    def _calendar(self, frames):
        axes = iter(frame.index for frame in frames.values())
        timeline = next(axes)
        if self.config.alignment == "union":
            for axis in axes:
                timeline = timeline.union(axis)
            if not timeline.equals(timeline.normalize()):
                raise ValueError("union requires daily UTC-midnight labels")
            if self.config.sessions is not None:
                calendar = pd.DatetimeIndex(self.config.sessions, name="datetime")
                if len(timeline.difference(calendar)):
                    raise ValueError("Bar outside supplied sessions")
                end = self.config.end_date
                timeline = calendar if end is None else calendar[calendar <= end]
        else:
            for axis in axes:
                if self.config.alignment == "strict" and not timeline.equals(axis):
                    raise ValueError("strict alignment requires identical timestamps")
                timeline = timeline.intersection(axis)
        return timeline.sort_values()

    def _prepare(self, frames):
        calendar = self._calendar(frames)
        warmup = self.config.warmup_bars
        start = self.config.start_date
        first = warmup if start is None else int(calendar.searchsorted(start))
        if first >= len(calendar):
            raise ValueError("no trading bars in requested date range")
        if first < warmup:
            raise ValueError("not enough bars before start_date for warmup")
        self.first_trading_datetime = calendar[first]
        offset = first - warmup
        self._timeline = calendar[offset:]
        if self.config.alignment == "union":
            from .universe.membership import universe_masks

            # Membership may predate both the first trade and the warmup window.
            observed = pd.DataFrame({s: calendar.isin(f.index) for s, f in frames.items()},
                                    index=calendar)

            def masks(at_open):
                state = universe_masks(observed, self.config.universe_changes, at_open=at_open)
                return tuple(mask.to_numpy()[offset:] for mask in state)

            self._open_masks = masks(True)
            self._close_masks = masks(False)
            self.session_records = []

        self._actions = {}
        self._action_indices = {}
        self._frames = {}
        self._columns = {}
        self._present = {}
        for symbol, frame in frames.items():
            aligned = frame.reindex(self._timeline).copy()
            if "div_cash" in frame:
                self._index_actions(symbol, frame)
                value = aligned.close * aligned.split_factor.astype(float) + aligned.div_cash.astype(float)
                aligned["returns"] = value / aligned.close.shift() - 1
            else:
                aligned["returns"] = aligned.close.pct_change(fill_method=None)
            self._frames[symbol] = aligned
            self._columns[symbol] = {field: series.to_numpy() for field, series in aligned.items()}
            self._present[symbol] = aligned.close.notna().to_numpy()
            source = self.metadata["sources"].setdefault(symbol, {})
            source["rows_in_replay"] = int(self._present[symbol].sum())
        self.metadata.update({
            "warmup_bars": warmup,
            "trading_bars": len(calendar) - first,
            "first_trading_datetime": self.first_trading_datetime.isoformat(),
            "last_trading_datetime": calendar[-1].isoformat(),
            "price_basis": "raw OHLC; adj_close is never substituted for execution prices",
        })

    def _index_actions(self, symbol, frame):
        dates = frame.index[(frame.div_cash != 0) | (frame.split_factor != 1)]
        dates = dates[dates >= self._timeline[0]].sort_values()
        indices = self._timeline.get_indexer(dates).tolist()
        for index, date in zip(indices, dates):
            if index == -1:
                raise ValueError(f"{symbol}: alignment drops corporate action on {date}")
            self._actions.setdefault(index, {})[symbol] = (
                frame.at[date, "div_cash"], frame.at[date, "split_factor"]
            )
        self._action_indices[symbol] = indices

    @property
    def bar_index(self):
        """Number of published sessions, including warmup."""
        return self._published

    @property
    def latest_symbol_data(self):
        """Compatibility snapshot. Materialize only the published prefix on request."""
        return {s: self.get_latest_bars(s, max(1, self._published)) for s in self.symbol_list}

    def update_bars(self):
        index = self._published
        if not self.continue_backtest or index == len(self._timeline):
            self.continue_backtest = False
            return False
        self.current_datetime = self._timeline[index]
        self.current_actions = self._actions.get(index, {}).copy()
        self.observed = {s for s, mask in self._present.items() if mask[index]}
        self.trading_enabled = index >= self.config.warmup_bars
        self._published = index + 1
        if self.config.alignment == "union":
            self._open_state = self._states_at(self._open_masks, index)
            self._close_state = self._states_at(self._close_masks, index)
            if self.trading_enabled:
                self._record_session()
        self.events.put(MarketEvent(self.current_datetime))
        return True

    def _states_at(self, masks, index):
        rows = (mask[index].tolist() for mask in masks)
        return dict(zip(self.symbol_list, zip(*rows)))

    def _record_session(self):
        for symbol, (member, suspended, delisted) in self._close_state.items():
            self.session_records.append(dict(
                datetime=self.current_datetime, symbol=symbol, observed=symbol in self.observed,
                member=member, suspended=suspended, delisted=delisted,
                open_buy_block=self.open_blocker(symbol, "BUY"),
                open_sell_block=self.open_blocker(symbol, "SELL"),
                close_buy_block=self.close_blocker(symbol, "BUY"),
                close_sell_block=self.close_blocker(symbol, "SELL"),
            ))

    @staticmethod
    def _state_blocker(state, direction):
        member, suspended, delisted = state
        if delisted:
            return "delisted"
        if suspended:
            return "suspended"
        if direction == "BUY" and not member:
            return "outside universe"
        return ""

    def open_blocker(self, symbol, direction):
        if self.config.alignment == "union":
            reason = self._state_blocker(self._open_state[symbol], direction)
            if reason:
                return reason
        return "" if symbol in self.observed else "missing opening bar"

    def close_blocker(self, symbol, direction):
        if self.config.alignment == "union":
            reason = self._state_blocker(self._close_state[symbol], direction)
            if reason:
                return reason
        if symbol not in self.observed:
            return "missing closing bar"
        if self.config.alignment == "union" and self._columns[symbol]["volume"][self._published - 1] == 0:
            return "zero volume at close"
        return ""

    def _window(self, N):
        if type(N) is not int or N <= 0:
            raise ValueError("N must be a positive integer")
        return slice(max(0, self._published - N), self._published)

    def _latest(self, symbol):
        if symbol not in self._columns:
            raise KeyError(symbol)
        if not self._published:
            raise ValueError(f"no published bars for {symbol}")
        return self._published - 1

    def get_latest_bars(self, symbol, N=1):
        window = self._window(N)
        frame = self._frames[symbol]
        return [(self._timeline[i], frame.iloc[i].copy()) for i in range(window.start, window.stop)]

    def get_latest_bar(self, symbol):
        index = self._latest(symbol)
        return self._timeline[index], self._frames[symbol].iloc[index].copy()

    def get_latest_bar_datetime(self, symbol):
        return self._timeline[self._latest(symbol)]

    def get_latest_bar_value(self, symbol, val_type):
        index = self._latest(symbol)
        return float(self._columns[symbol][val_type][index])

    def get_latest_bars_values(self, symbol, val_type, N=1):
        window = self._window(N)
        return self._columns[symbol][val_type][window].astype(float, copy=True)

    def get_adjusted_closes(self, symbol, N):
        """Apply published actions in reverse order, preserving gaps as NaN."""
        window = self._window(N)
        raw = self._columns[symbol]["close"]
        prices = raw[window].astype(float, copy=True)
        indices = self._action_indices.get(symbol, ())
        left = bisect_right(indices, window.start)
        right = bisect_left(indices, window.stop)
        scale = 1.0
        end = len(prices)
        for index in reversed(indices[left:right]):
            # The action affects every prior observation, even across missing bars.
            pos = index - window.start
            prices[pos:end] *= scale
            cash, factor = self._actions[index][symbol]
            scale /= float(factor) + float(cash) / float(raw[index])
            end = pos
        if scale != 1.0:
            prices[:end] *= scale
        return prices


class HistoricCSVDataHandlerHFT(HistoricCSVDataHandler):
    """Compatibility adapter; named Polygon-style OHLC columns use the same replay code."""
