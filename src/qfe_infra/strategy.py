"""One strategy per Backtest; callbacks track actual fills and outstanding orders."""

from abc import ABC, abstractmethod

from .event import FillEvent, MarketEvent, OrderUpdate, ShareChangeEvent, SignalEvent, TargetWeightsEvent


class Strategy(ABC):
    def __init__(self, bars, events, strategy_id="strategy"):
        self.bars = bars
        self.events = events
        self.symbol_list = bars.symbol_list
        self.strategy_id = strategy_id
        self.positions = dict.fromkeys(self.symbol_list, 0)
        self.pending_symbols = set()

    @abstractmethod
    def calculate_signals(self, event: MarketEvent):
        """Only this callback may enqueue signals; warmup is visible but not tradable."""

    def emit_signal(self, symbol, signal_type, strength=1.0):
        self.events.put(SignalEvent(
            self.strategy_id, symbol, self.bars.current_datetime, signal_type, strength
        ))

    def emit_shares(self, symbol, shares):
        """Request a signed change subject to the same close and open risk checks."""
        self.events.put(ShareChangeEvent(self.strategy_id, symbol, self.bars.current_datetime, shares))

    def emit_targets(self, weights):
        """Submit a symbol-to-weight mapping for the current close."""
        self.events.put(TargetWeightsEvent(
            self.strategy_id, self.bars.current_datetime, tuple(weights.items())
        ))

    def on_order_update(self, update: OrderUpdate):
        if update.order.strategy_id != self.strategy_id:
            return
        if update.status == "SUBMITTED":
            self.pending_symbols.add(update.order.symbol)
        elif update.status in {"FILLED", "REJECTED", "CANCELLED"}:
            self.pending_symbols.discard(update.order.symbol)

    def on_fill(self, fill: FillEvent):
        if fill.strategy_id == self.strategy_id:
            sign = 1 if fill.direction == "BUY" else -1
            self.positions[fill.symbol] += sign * fill.quantity

    def on_corporate_action(self, update):
        self.positions[update.symbol] = update.shares_after
