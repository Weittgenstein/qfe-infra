"""Orders are submitted at a close and matched at the next common bar's open."""

from abc import ABC, abstractmethod

from .event import FillEvent, OrderUpdate


class ExecutionHandler(ABC):
    @abstractmethod
    def estimate_price(self, price, direction): ...

    @abstractmethod
    def calculate_commission(self, quantity): ...

    @abstractmethod
    def execute_order(self, event): ...

    @abstractmethod
    def on_market(self, event): ...

    @abstractmethod
    def cancel_pending(self, timestamp): ...


class SimulatedExecutionHandler(ExecutionHandler):
    def __init__(self, events, bars, portfolio, config):
        self.events = events
        self.bars = bars
        self.portfolio = portfolio
        self.config = config
        self.pending_orders = {}

    def estimate_price(self, price, direction):
        sign = 1 if direction == "BUY" else -1
        return float(price) * (1 + sign * self.config.slippage_bps / 10_000)

    def calculate_commission(self, quantity):
        return max(self.config.minimum_commission, quantity * self.config.commission_per_share)

    def execute_order(self, event):
        if event.type != "ORDER" or event.order_type != "MKT":
            raise ValueError("simulator supports market OrderEvent only")
        if event.order_id in self.pending_orders:
            raise ValueError("duplicate submitted order_id")
        if self.portfolio.order_status(event.order_id) != "SUBMITTED":
            raise ValueError("order must pass Portfolio checks before execution")
        self.pending_orders[event.order_id] = event

    def _cancel(self, timestamp, reason, symbols=None):
        for key, order in tuple(self.pending_orders.items()):
            if symbols is None or order.symbol in symbols:
                self.pending_orders.pop(key)
                yield OrderUpdate(order, "CANCELLED", timestamp, reason)

    def cancel_for_splits(self, timestamp, symbols):
        return self._cancel(timestamp, "split: prior share basis", symbols)

    def cancel_pending(self, timestamp):
        return self._cancel(timestamp, "end_of_data: no future bar")

    def _match(self, order, when):
        blocker = getattr(self.bars, "open_blocker", None)
        if blocker is not None:
            reason = blocker(order.symbol, order.direction)
            if reason:
                return OrderUpdate(order, "CANCELLED", when, reason)
        raw = self.bars.get_latest_bar_value(order.symbol, "open")
        price = self.estimate_price(raw, order.direction)
        fee = self.calculate_commission(order.quantity)
        reason = self.portfolio.check_order(order, price, fee)
        if reason:
            return OrderUpdate(order, "REJECTED", when, reason)
        return FillEvent(fill_id=f"fill-{order.order_id}", order_id=order.order_id,
                         strategy_id=order.strategy_id, timeindex=when, symbol=order.symbol,
                         exchange="SIMULATED", quantity=order.quantity, direction=order.direction,
                         fill_price=price, commission=fee)

    def on_market(self, event):
        # A later check must see the previous outcome already booked.
        for order in tuple(self.pending_orders.values()):
            if order.datetime < event.datetime:
                outcome = self._match(order, event.datetime)
                self.pending_orders.pop(order.order_id)
                yield outcome
