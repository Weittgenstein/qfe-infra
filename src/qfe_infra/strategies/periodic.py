"""Close-time target batches on the first replay session of each period."""

from ..allocation.rebalance import validate_targets
from ..strategy import Strategy
from ..universe.membership import session_label


class PeriodicTargetStrategy(Strategy):
    """Use only the current session's target mapping, without forward filling."""

    def __init__(self, bars, events, schedule, frequency="daily", strategy_id="periodic"):
        super().__init__(bars, events, strategy_id)
        if frequency not in ("daily", "weekly", "monthly"):
            raise ValueError("frequency must be daily, weekly or monthly")
        self.frequency = frequency
        self.previous_period = None
        self.schedule = {}
        for key, weights in schedule.items():
            if not isinstance(key, str):
                raise TypeError("Use ISO date strings as schedule keys for JSON export")
            day = session_label(key)
            if day in self.schedule:
                raise ValueError(f"Duplicate target session: {day}")
            validate_targets(weights)
            if set(weights).difference(self.symbol_list):
                raise ValueError("Unknown target symbol in schedule")
            self.schedule[day] = dict(weights)

    def calculate_signals(self, event):
        if not self.bars.trading_enabled:
            return
        day = session_label(event.datetime)
        if self.frequency == "weekly":
            period = day.isocalendar()[:2]
        elif self.frequency == "monthly":
            period = (day.year, day.month)
        else:
            period = day
        if period == self.previous_period:
            return
        self.previous_period = period
        weights = self.targets_for(day)
        if weights:
            self.emit_targets(weights)

    def targets_for(self, day):
        return self.schedule.get(day)
