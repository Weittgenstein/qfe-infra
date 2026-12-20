"""Compatibility namespace for pre-S7 imports and serialized QFE Infra types."""

import qfe_infra as _engine
from qfe_infra import Backtest, BacktestConfig, BacktestResult, __version__

from . import _aliases

__all__ = ["Backtest", "BacktestConfig", "BacktestResult"]

# Expose the implementation tree to package discovery tools such as pkgutil.
__path__ = [*__path__, *_engine.__path__]


def __getattr__(name):
    """Expose submodules loaded by the original package initializer, such as q.config."""
    if not name.startswith("_") and name in vars(_engine):
        return getattr(_engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {name for name in vars(_engine) if not name.startswith("_")})
