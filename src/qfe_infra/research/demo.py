"""Deterministic synthetic daily bars shared by offline studies."""
import numpy as np
import pandas as pd

from ..universe import MarketPanel


def demo(directory, *, seed=42, periods=600, count=30):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=periods)
    symbols = [f"DEMO{i:02d}" for i in range(count)]
    market = rng.normal(0, .006, len(dates))
    for symbol in symbols:
        close = 100 * np.exp(np.cumsum(market + rng.normal(.0001, .015, len(dates))))
        opening = np.r_[100, close[:-1]] * np.exp(rng.normal(0, .004, len(dates)))
        pd.DataFrame(dict(datetime=dates, open=opening, close=close,
                          high=np.maximum(opening, close) * 1.005,
                          low=np.minimum(opening, close) * .995,
                          volume=rng.integers(100_000, 1_000_000, len(dates)))).to_csv(
                              directory / f"{symbol}.csv", index=False)
    return MarketPanel.from_csv(directory, symbols)
