"""Economic research, financial models and simulated execution.

Start with `qfe capabilities` or `from qfe_infra.capabilities import discover`.
Search by keyword, inspect each method's assumptions and request evidence by
identifier. Discovery reads no study data and cannot authorize a calculation.
The root exports the original bar replay API.
"""

from ._version import __version__
from .backtest import Backtest
from .config import BacktestConfig
from .result import BacktestResult

__all__ = ["Backtest", "BacktestConfig", "BacktestResult"]
