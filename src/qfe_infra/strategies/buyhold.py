from ..strategy import Strategy


class BuyAndHoldStrategy(Strategy):
    """Buy when flat, retry on a later bar after rejection, never voluntarily exit."""

    def __init__(self, bars, events, strategy_id="buyhold"):
        super().__init__(bars, events, strategy_id)

    def calculate_signals(self, event):
        if not self.bars.trading_enabled:
            return
        for symbol in self.symbol_list:
            if self.positions[symbol] == 0 and symbol not in self.pending_symbols:
                self.emit_signal(symbol, "LONG")

