"""Synchronous, caller-owned arrays for native/replay.h. No automatic loading."""
import ctypes as ct
from dataclasses import dataclass, fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from .config import BacktestConfig

ABI = 2
_ERRORS = {
    1: "null buffer", 2: "invalid replay dimensions", 3: "invalid account settings",
    4: "timestamps must increase", 5: "invalid market data or split",
    6: "invalid signed quantity", 7: "fractional shares after split",
    8: "account overflow or nonfinite arithmetic",
}


def _check(code):
    if code:
        raise ValueError(_ERRORS.get(code, f"unknown native replay error {code}"))


class _Input(ct.Structure):
    _fields_ = [
        *((name, ct.c_uint64) for name in ("sessions", "symbols", "accounts", "cells", "orders")),
        ("lot", ct.c_int64),
        *((name, ct.c_double) for name in ("capital", "weight", "per_share", "minimum", "bps")),
        *((name, ct.c_void_p) for name in
          ("times", "open", "close", "dividend_units", "dividend_scale",
           "numerator", "denominator", "quantities")),
    ]


@dataclass(frozen=True)
class Inputs:
    config: BacktestConfig
    times: np.ndarray
    open: np.ndarray
    close: np.ndarray
    dividend_units: np.ndarray
    dividend_scale: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray
    quantities: np.ndarray

    def layout(self):
        """Validate before exposing any pointer. Caller keeps self alive throughout the call."""
        if self.quantities.ndim != 3 or not self.quantities.size:
            raise ValueError("Expected nonempty account × session × symbol quantities")
        accounts, sessions, symbols = self.quantities.shape
        cfg = self.config
        if len(cfg.symbol_list) != symbols or cfg.lot_size > np.iinfo(np.int64).max:
            raise ValueError("Account does not match the replay layout")
        addresses = []
        for field in fields(self)[1:]:
            name = field.name
            array = getattr(self, name)
            dtype = np.float64 if name in ("open", "close") else np.int64
            shape = {"times": (sessions,), "quantities": self.quantities.shape}.get(name, (sessions, symbols))
            if (not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array)
                    or array.dtype != dtype or array.shape != shape
                    or not array.flags.c_contiguous or not array.flags.aligned):
                raise ValueError(f"Expected aligned contiguous {name} with shape {shape} and dtype {dtype}")
            addresses.append(array.ctypes.data)
        return _Input(sessions, symbols, accounts, sessions * symbols, self.quantities.size,
                      cfg.lot_size, cfg.initial_capital, cfg.max_position_weight,
                      cfg.commission_per_share, cfg.minimum_commission, cfg.slippage_bps, *addresses)


@dataclass(frozen=True)
class Ledger:
    positions: np.ndarray
    status: np.ndarray
    prices: np.ndarray
    fees: np.ndarray
    cash: np.ndarray
    nav: np.ndarray
    commission: np.ndarray
    reserved: np.ndarray

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.uint8),
                   np.zeros(shape), np.zeros(shape), *(np.zeros(shape[:2]) for _ in range(4)))


class _Output(ct.Structure):
    _fields_ = [
        ("orders", ct.c_uint64), ("snapshots", ct.c_uint64),
        *((field.name, ct.c_void_p) for field in fields(Ledger)),
    ]


# ctypes keeps the image mapped after its wrapper is collected. Share one
# validated handle per build, including across simultaneous batch constructors.
_images = {}
_load_lock = Lock()


class NativeReplay:
    """Load only an explicitly selected trusted, self-contained shared library."""

    def __init__(self, library):
        payload = Path(library).read_bytes()
        self.sha256 = sha256(payload).hexdigest()
        with _load_lock:
            if self.sha256 not in _images:
                _images[self.sha256] = self._load(payload)
            self._library = _images[self.sha256]

    @staticmethod
    def _load(payload):
        # dlopen may reuse an earlier image if a library was rebuilt in place.
        # Load the exact bytes fingerprinted above from a unique path on Linux.
        with TemporaryDirectory() as directory:
            image = Path(directory) / "libqfe_replay.so"
            image.write_bytes(payload)
            lib = ct.CDLL(str(image))
        try:
            lib.qfe_replay_abi.argtypes = []
            lib.qfe_replay_abi.restype = ct.c_uint32
            if lib.qfe_replay_abi() != ABI:
                raise ValueError("Unsupported native replay ABI")
            lib.qfe_validate.argtypes = [ct.POINTER(_Input)]
            lib.qfe_validate.restype = ct.c_int
            lib.qfe_replay.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
            lib.qfe_replay.restype = ct.c_int
        except AttributeError as exc:
            raise ValueError("Missing native replay ABI") from exc
        return lib

    def validate(self, inputs):
        layout = inputs.layout()
        _check(self._library.qfe_validate(ct.byref(layout)))

    def run(self, inputs):
        layout = inputs.layout()
        result = Ledger.zeros(inputs.quantities.shape)
        output = _Output(result.positions.size, result.cash.size,
                         *(getattr(result, field.name).ctypes.data for field in fields(result)))
        _check(self._library.qfe_replay(ct.byref(layout), ct.byref(output)))
        return result
