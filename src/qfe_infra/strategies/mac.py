import numpy as np

from ..strategy import Strategy


class MovingAverageCrossStrategy(Strategy):
    """Long/flat moving-average strategy; requires a complete long window."""

    def __init__(self, bars, events, short_window=20, long_window=100, strategy_id="mac"):
        super().__init__(bars, events, strategy_id)
        if type(short_window) is not int or type(long_window) is not int:
            raise ValueError("moving-average windows must be integers")
        if not 0 < short_window < long_window:
            raise ValueError("require 0 < short_window < long_window")
        self.short_window = short_window
        self.long_window = long_window

    def calculate_signals(self, event):
        if not self.bars.trading_enabled:
            return
        for symbol in self.symbol_list:
            if symbol in self.pending_symbols:
                continue
            if hasattr(self.bars, "get_adjusted_closes"):
                prices = self.bars.get_adjusted_closes(symbol, self.long_window)
            else:
                prices = self.bars.get_latest_bars_values(symbol, "close", self.long_window)
            if len(prices) < self.long_window:
                continue
            short = np.mean(prices[-self.short_window:])
            long = np.mean(prices)
            if short > long and self.positions[symbol] == 0:
                self.emit_signal(symbol, "LONG")
            elif short < long and self.positions[symbol] > 0:
                self.emit_signal(symbol, "EXIT")

