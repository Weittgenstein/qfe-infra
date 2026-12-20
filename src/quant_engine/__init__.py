"""Compatibility namespace for pre-S7 imports and serialized QFE Infra types."""

import qfe_infra as _engine
from qfe_infra import Backtest, BacktestConfig, BacktestResult, __version__

from . import _aliases

__all__ = ["Backtest", "BacktestConfig", "BacktestResult"]

# Expose the implementation tree to package discovery tools such as pkgutil.
__path__ = [*__path__, *_engine.__path__]
