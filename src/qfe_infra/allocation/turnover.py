"""Attribute turnover and execution costs to the originating target decision."""

from dataclasses import dataclass
from math import fsum

import pandas as pd


def one_way(changes, equity):
    """Larger side of signed notionals, including purchases funded from cash."""
    amounts = list(changes)
    buys = fsum(x for x in amounts if x > 0)
    sales = fsum(-x for x in amounts if x < 0)
    return max(buys, sales) / equity


@dataclass
class RebalanceRecord:
    datetime: pd.Timestamp
    equity: float
    target_turnover: float
    planned_turnover: float
    orders: int
    fills: int = 0
    bought: float = 0.0
    sold: float = 0.0
    filled_turnover: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0

    @classmethod
    def from_plan(cls, event, holdings, marks, trades):
        equity = holdings["total"]
        targets = (weight * equity - holdings[symbol] for symbol, weight in event.targets)
        planned = (trade.quantity * marks[trade.symbol] * (1 if trade.direction == "BUY" else -1)
                   for trade in trades)
        return cls(event.datetime, equity, one_way(targets, equity), one_way(planned, equity),
                   len(trades))

    def record_fill(self, fill, opening_price):
        value = fill.quantity * fill.fill_price
        if fill.direction == "BUY":
            self.bought += value
            self.slippage += fill.quantity * (fill.fill_price - opening_price)
        else:
            self.sold += value
            self.slippage += fill.quantity * (opening_price - fill.fill_price)
        self.fills += 1
        self.commission += fill.commission
        self.filled_turnover = max(self.bought, self.sold) / self.equity
