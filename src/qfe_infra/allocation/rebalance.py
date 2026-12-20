"""Size whole market orders from one close's marked account."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import floor, fsum, isfinite
from numbers import Real


@dataclass(frozen=True)
class TargetTrade:
    symbol: str
    direction: str
    quantity: int
    estimated_price: float
    commission: float

    @property
    def cash_change(self):
        gross = self.quantity * self.estimated_price
        return (gross if self.direction == "SELL" else -gross) - self.commission


def validate_targets(weights):
    if not isinstance(weights, Mapping):
        raise TypeError("Pass a mapping of symbols to target weights")
    for symbol, weight in weights.items():
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("Expected nonempty symbol names")
        if isinstance(weight, bool) or not isinstance(weight, Real) or not 0 <= weight <= 1:
            raise ValueError(f"{symbol}: expected a target weight in [0, 1]")
    if fsum(weights.values()) > 1 + 1e-12:
        raise ValueError("Total target weight exceeds one")


def plan_target_orders(weights, *, positions, marks, equity, available_cash, pending,
                       config, execution):
    """Return sell-first trades without mutating the account or reserving cash."""
    validate_targets(weights)
    if not isfinite(equity) or equity <= 0 or not isfinite(available_cash) or available_cash < -1e-8:
        raise ValueError("Invalid account equity or available cash")
    lot = config.lot_size
    sells, buys = [], []
    for symbol in sorted(weights):
        if symbol not in positions:
            raise ValueError(f"Unknown target symbol: {symbol}")
        if weights[symbol] > config.max_position_weight + 1e-12:
            raise ValueError(f"{symbol}: target exceeds max_position_weight")
        if symbol in pending:
            continue
        mark = marks[symbol]
        if not isfinite(mark) or mark <= 0:
            raise ValueError(f"{symbol}: invalid close mark")
        # Round the target down, then preserve split-created odd shares
        # unless liquidating. Avoid losing a lot at a floating-point boundary.
        desired = floor(equity * weights[symbol] / mark / lot + 1e-12) * lot
        current = positions[symbol]
        delta = desired - current
        quantity = abs(delta) // lot * lot if desired else current
        if quantity:
            (sells if delta < 0 else buys).append((symbol, quantity))

    if config.max_turnover is not None:
        # Limit both sides against the same decision equity. Scaling the
        # differences before funding lets us recompute sale proceeds and fees.
        budget = equity * config.max_turnover
        gross = max(fsum(marks[s] * q for s, q in side) for side in (sells, buys))
        if gross > budget:
            factor = budget / gross

            def scaled(side):
                for symbol, quantity in side:
                    lots = floor(quantity * factor / lot + 1e-12)
                    if lots:
                        yield symbol, lots * lot

            sells, buys = list(scaled(sells)), list(scaled(buys))

    trades = []
    cash = available_cash
    for symbol, quantity in sells:
        price = execution.estimate_price(marks[symbol], "SELL")
        trade = TargetTrade(symbol, "SELL", quantity, price, execution.calculate_commission(quantity))
        # A tiny sale may cost more than its proceeds.
        if cash + trade.cash_change >= -1e-8:
            trades.append(trade)
            cash += trade.cash_change

    for symbol, quantity in buys:
        mark = marks[symbol]
        price = execution.estimate_price(mark, "BUY")
        # With nondecreasing commissions, feasibility is monotone in lots.
        low, high = 0, quantity // lot
        while low < high:
            mid = (low + high + 1) // 2
            shares = mid * lot
            fee = execution.calculate_commission(shares)
            after = equity - fee - shares * (price - mark)
            value = (positions[symbol] + shares) * mark
            if (shares * price + fee <= cash + 1e-8
                    and value <= config.max_position_weight * after + 1e-8):
                low = mid
            else:
                high = mid - 1
        if low:
            shares = low * lot
            trade = TargetTrade(symbol, "BUY", shares, price, execution.calculate_commission(shares))
            trades.append(trade)
            cash += trade.cash_change
    return trades
