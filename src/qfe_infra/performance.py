"""Metrics consume full-precision account values; formatting is a UI concern."""

from math import isfinite

import numpy as np
import pandas as pd


def create_sharpe_ratio(returns, periods=252):
    """Zero benchmark, sample std (ddof=1); undefined Sharpe is None, not infinity."""
    if not isfinite(periods) or periods <= 0:
        raise ValueError("periods must be finite and positive")
    values = pd.Series(returns, dtype=float).dropna()
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite")
    if len(values) < 2:
        return None
    volatility = values.std(ddof=1)
    if volatility == 0:
        return None
    return float(np.sqrt(periods) * values.mean() / volatility)


def create_drawdowns(pnl):
    """Positive peak-relative drawdown; duration is observations, not elapsed days."""
    curve = pd.Series(pnl, dtype=float)
    if curve.empty or not np.isfinite(curve).all() or (curve <= 0).any():
        raise ValueError("equity curve must be nonempty, finite and positive")
    drawdown = 1.0 - curve / curve.cummax()
    count = longest = 0
    for value in drawdown:
        count = count + 1 if value > 0 else 0
        longest = max(longest, count)
    return drawdown, float(drawdown.max()), longest


def summary_stats(curve, periods_per_year):
    _, max_dd, duration = create_drawdowns(curve.equity_curve)
    return {
        "total_return": float(curve.equity_curve.iloc[-1] - 1.0),
        "sharpe_ratio": create_sharpe_ratio(curve.returns.iloc[1:], periods_per_year),
        "max_drawdown": max_dd,
        "drawdown_duration": duration,
        "final_equity": float(curve.total.iloc[-1]),
        "total_commission": float(curve.commission.iloc[-1]),
        "observations": len(curve) - 1,
    }

