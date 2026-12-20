"""Receive-ordered tick headers and independent sequence domains for offline replay."""
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from struct import Struct
from typing import Iterable

import numpy as np


# v1 uses little-endian scalars and no padding, including in memory-mapped files.
TICK_DTYPE = np.dtype([("venue", "<u4"), ("channel", "<u4"), ("sequence", "<i8"),
                       ("exchange_ns", "<i8"), ("receive_ns", "<i8"), ("snapshot", "u1")])
_HEADER = Struct("<IIqqqB")


@dataclass(frozen=True, slots=True)
class Tick:
    """One message, with nanosecond timestamps in the same clock domain."""
    venue: int
    channel: int
    sequence: int
    exchange_ns: int
    receive_ns: int
    snapshot: bool = False

    def __post_init__(self):
        if (any(type(x) is not int or not 0 <= x < 2**32 for x in (self.venue, self.channel))
                or any(type(x) is not int or not 0 <= x < 2**63
                       for x in (self.sequence, self.exchange_ns, self.receive_ns))
                or self.exchange_ns > self.receive_ns or type(self.snapshot) is not bool):
            raise ValueError("Invalid tick header")


class Status(IntEnum):
    SNAPSHOT = 1  # install the complete state
    APPLY = 2     # apply one consecutive increment
    GAP = 3       # invalidate state immediately
    WAIT = 4      # no usable base yet
    STALE = 5     # duplicate or older than the channel high-water mark


class SequenceTracker:
    """One replay session. A gap requires a snapshot covering all seen sequence numbers."""

    def __init__(self):
        self._states = {}
        self._received = -1

    def update(self, tick: Tick) -> Status:
        if not isinstance(tick, Tick):
            raise TypeError("Expected a Tick")
        return self._advance(tick.venue, tick.channel, tick.sequence,
                             tick.exchange_ns, tick.receive_ns, tick.snapshot)

    def _advance(self, venue, channel, seq, exchange, received, snapshot):
        if received < self._received:
            raise ValueError("Receive time moved backwards")
        key = venue, channel
        high, stamp, live = self._states.get(key, (-1, -1, False))
        if seq < high or (seq == high and (live or not snapshot)):
            self._received = received
            return Status.STALE
        if exchange < stamp:
            raise ValueError("Channel exchange time moved backwards")
        self._received = received
        if snapshot:
            status = Status.SNAPSHOT
        elif not live:
            status = Status.WAIT
        elif seq == high + 1:
            status = Status.APPLY
        else:
            status = Status.GAP
        self._states[key] = seq, exchange, status in (Status.SNAPSHOT, Status.APPLY)
        return status


def pack(ticks: Iterable[Tick]) -> np.ndarray:
    """Materialize consecutive headers once. The caller owns the returned array."""
    def records():
        for t in ticks:
            if not isinstance(t, Tick):
                raise TypeError("Expected a Tick")
            yield t.venue, t.channel, t.sequence, t.exchange_ns, t.receive_ns, t.snapshot
    return np.fromiter(records(), dtype=TICK_DTYPE)


def _check_layout(rows):
    if (not isinstance(rows, np.ndarray) or rows.ndim != 1 or rows.dtype != TICK_DTYPE
            or not rows.flags.c_contiguous):
        raise ValueError("Expected a contiguous vector of v1 tick headers")


def scan(rows: np.ndarray) -> np.ndarray:
    """Scan one complete receive-ordered session, retaining input order on ties."""
    _check_layout(rows)
    tracker = SequenceTracker()
    result = np.empty(len(rows), dtype=np.uint8)
    for i, fields in enumerate(_HEADER.iter_unpack(rows)):
        _, _, seq, exchange, received, snapshot = fields
        try:
            if seq < 0 or not 0 <= exchange <= received or snapshot > 1:
                raise ValueError("Invalid tick header")
            result[i] = tracker._advance(*fields)
        except ValueError as exc:
            raise ValueError(f"Invalid tick at row {i}") from exc
    return result


class NativeScanner:
    """Explicitly load a trusted v1 build. Never mutate input during scan."""

    def __init__(self, library: str | Path):
        import ctypes
        self._library = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        fn = getattr(self._library, "qfe_ticks_scan_v1", None)
        if fn is None:  # Libraries built before the QFE rename expose only this symbol.
            fn = self._library.quant_ticks_scan_v1
        fn.argtypes = [np.ctypeslib.ndpointer(dtype=TICK_DTYPE, ndim=1, flags="C_CONTIGUOUS"),
                       ctypes.c_size_t,
                       np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS,WRITEABLE")]
        fn.restype = ctypes.c_size_t
        self._scan = fn

    def scan(self, rows: np.ndarray) -> np.ndarray:
        """One synchronous call per session. The returned array belongs to Python."""
        _check_layout(rows)
        result = np.empty(len(rows), dtype=np.uint8)
        error = self._scan(rows, len(rows), result)
        if error > len(rows):
            raise RuntimeError("Native scanner failed")
        if error:
            raise ValueError(f"Invalid tick at row {error-1}")
        return result
