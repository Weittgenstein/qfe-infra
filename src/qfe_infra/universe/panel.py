"""Daily date-by-symbol matrices for offline factor research."""

import json
from pathlib import Path

import pandas as pd

from ..data import read_symbol_csv
from .membership import session_label, universe_masks


class MarketPanel:
    """Use from_csv or from_snapshot. Public data accessors return copies."""

    def __init__(self, fields, metadata):
        self._fields = fields
        self.metadata = metadata

    @property
    def sessions(self):
        return self._fields["close"].index.copy(deep=True)

    @property
    def symbols(self):
        return tuple(self._fields["close"].columns)

    @classmethod
    def from_snapshot(cls, directory, *, changes=None, min_history=1):
        """Read a project US equity export and include even market-wide gaps."""
        from ..datasets.calendar import expected_sessions

        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["format_version"] not in (1, 2) or manifest["price_basis"] != "raw"
                or manifest["currency"] != "USD"):
            raise ValueError("Expected a raw USD snapshot in format 1 or 2")
        files = manifest["files"]
        if any(not name.endswith(".csv") for name in files):
            raise ValueError("Unexpected snapshot filename")
        sessions = expected_sessions(
            manifest["exchange"], session_label(manifest["requested_start"]).date(),
            session_label(manifest["requested_end"]).date(),
        )
        return cls._load(root, [name[:-4] for name in files], sorted(sessions),
                         changes, min_history, manifest)

    @classmethod
    def from_csv(cls, directory, symbols, *, sessions=None, changes=None, min_history=1):
        """Default to the union of observed dates. Supply sessions to detect shared gaps."""
        if isinstance(symbols, str):
            raise ValueError("Pass a sequence of symbols")
        return cls._load(Path(directory), list(symbols), sessions, changes, min_history, None)

    @classmethod
    def _load(cls, root, symbols, sessions, changes, min_history, manifest):
        if not symbols or any(not isinstance(s, str) or not s or s in (".", "..")
                              or any(c in s for c in "/\\:") for s in symbols):
            raise ValueError("Provide plain symbol names")
        if len(set(symbols)) != len(symbols):
            raise ValueError("Duplicate symbols")
        if type(min_history) is not int or min_history < 1:
            raise ValueError("min_history must be a positive integer")
        frames = {}
        sources = {}
        for symbol in symbols:
            path = root / f"{symbol}.csv"
            frame, digest = read_symbol_csv(path, symbol)
            if not frame.index.equals(frame.index.normalize()):
                raise ValueError(f"{symbol}: expected daily UTC-midnight labels")
            has_actions = "div_cash" in frame
            if manifest is not None:
                entry = manifest["files"][path.name]
                if entry["sha256"] != digest or entry["rows"] != len(frame):
                    raise ValueError(f"{symbol}: snapshot checksum or row count mismatch")
                if has_actions != (manifest["format_version"] == 2):
                    raise ValueError(f"{symbol}: action columns do not match snapshot format")
            if not has_actions:
                frame["div_cash"], frame["split_factor"] = 0, 1
            frames[symbol] = frame
            sources[symbol] = dict(sha256=digest, action_columns=has_actions)

        if sessions is None:
            timeline = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
        else:
            timeline = pd.DatetimeIndex([session_label(day) for day in sessions])
            if timeline.empty or timeline.has_duplicates or not timeline.is_monotonic_increasing:
                raise ValueError("Expected nonempty, strictly increasing sessions")
            for symbol, frame in frames.items():
                extra = frame.index.difference(timeline)
                if len(extra):
                    raise ValueError(f"{symbol}: bar outside supplied sessions on {extra[0]}")
        timeline.name = "datetime"
        fields = {}
        for field in ("open", "high", "low", "close", "volume", "div_cash", "split_factor"):
            fields[field] = pd.DataFrame(
                {s: frame[field].astype(float) for s, frame in frames.items()}, index=timeline
            ).rename_axis(columns="symbol")

        metadata = dict(sources=sources, min_history=min_history,
                        membership="first_observation" if changes is None else "explicit",
                        timeline="union" if sessions is None else "supplied")
        if manifest:
            metadata.update(vendor=manifest["vendor"], exchange=manifest["exchange"], timeline="XNYS")
        return cls._from_observations(fields, metadata, changes)

    @classmethod
    def _from_observations(cls, fields, metadata, changes):
        """Compute masks and returns after raw observations have been aligned by identity."""
        close = fields["close"]
        min_history = metadata["min_history"]
        observed = close.notna()
        member, suspended, delisted = universe_masks(observed, changes)
        tradable = observed & (fields["volume"] > 0) & ~suspended & ~delisted
        history_ready = observed.rolling(min_history).sum().eq(min_history)
        fields.update(
            observed=observed, member=member, suspended=suspended, delisted=delisted, tradable=tradable,
            history_ready=history_ready, eligible=member & tradable & history_ready,
            returns=(close * fields["split_factor"] + fields["div_cash"]) / close.shift() - 1,
        )
        return cls(fields, metadata)

    def _with_fields(self, fields, **metadata):
        """Share immutable source matrices while adding aligned research fields."""
        if self._fields.keys() & fields.keys() or self.metadata.keys() & metadata.keys():
            raise ValueError("Cannot replace existing panel fields or metadata")
        reference = self._fields["close"]
        if any(not f.index.equals(reference.index) or not f.columns.equals(reference.columns)
               for f in fields.values()):
            raise ValueError("Expected matching panel axes")
        return type(self)({**self._fields, **fields}, {**self.metadata, **metadata})

    def history(self, field, *, as_of):
        """Return all sessions through the specified close, never later rows."""
        return self._fields[field].loc[:session_label(as_of)].copy()

    def to_long(self, *, as_of, eligible_only=False):
        """Return one row per (datetime, symbol), retaining missing observations by default."""
        cutoff = session_label(as_of)
        dates = self._fields["close"].loc[:cutoff].index
        index = pd.MultiIndex.from_product([dates, self.symbols], names=["datetime", "symbol"])
        frame = pd.DataFrame(
            {name: values.iloc[:len(dates)].to_numpy().reshape(-1)
             for name, values in self._fields.items()}, index=index
        )
        return frame.loc[frame.eligible] if eligible_only else frame

    def cross_section(self, day, *, eligible_only=False):
        stamp = session_label(day)
        if stamp not in self._fields["close"].index:
            raise ValueError(f"Unknown session: {stamp}")
        frame = pd.DataFrame({name: values.loc[stamp] for name, values in self._fields.items()})
        return frame.loc[frame.eligible] if eligible_only else frame

    def eligible_symbols(self, day):
        """Symbols passing membership, liquidity, suspension and history checks."""
        return tuple(self.cross_section(day, eligible_only=True).index)
