"""Deterministic open, decision and snapshot phases for bar strategies."""

from dataclasses import asdict
import logging
from queue import Queue
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._version import __version__
from .config import BacktestConfig
from .data import HistoricCSVDataHandler, HistoricCSVDataHandlerHFT
from .event import FillEvent, OrderUpdate, ShareChangeEvent, TargetWeightsEvent
from .execution import SimulatedExecutionHandler
from .portfolio import Portfolio
from .result import BacktestResult
from .strategies import BuyAndHoldStrategy

if TYPE_CHECKING:
    from .instruments import InstrumentRegistry

logger = logging.getLogger(__name__)


class _SessionQueue(Queue):
    """Single producer at a time. Consume a fixed FIFO batch before changing phases."""

    notifying = False

    def put(self, *args, **kwargs):
        if self.notifying:
            raise ValueError("strategy notification callbacks must not enqueue events")
        return super().put(*args, **kwargs)

    def get(self, *args, **kwargs):
        if self.notifying:
            raise ValueError("strategy notification callbacks must not consume events")
        return super().get(*args, **kwargs)

    def notify(self, callback, value):
        self.notifying = True
        try:
            callback(value)
        finally:
            self.notifying = False

    def take(self, kind):
        event = self.get_nowait()
        if getattr(event, "type", None) != kind:
            raise ValueError(f"Expected {kind} event in the current replay phase")
        return event


class Backtest:
    """Run one portfolio on an ordered sequence of published market observations."""

    def __init__(self, config: BacktestConfig, data_handler=None,
                 execution_handler=SimulatedExecutionHandler, portfolio=Portfolio,
                 strategy=BuyAndHoldStrategy, strat_params_dict=None, *,
                 instruments: "InstrumentRegistry | None" = None):
        self.config = config
        self.events = _SessionQueue()
        self._has_run = False
        self._action_records = []
        self._signal_records = []
        self._update_records = []
        self.signals = self.orders = self.fills = 0
        self._contracts = None
        if instruments is not None:
            from .instruments import EquityContracts

            self._contracts = EquityContracts(instruments, config)

        default = HistoricCSVDataHandlerHFT if config.data_format == "hft" else HistoricCSVDataHandler
        self.data_handler_cls = data_handler or default
        self.data_handler = feed = self.data_handler_cls(self.events, config)
        if self._contracts is not None:
            feed.current_contracts = self._contracts.current
        self.strat_params_dict = dict(strat_params_dict or {})
        self.strategy_cls = strategy
        self.strategy = strategy(feed, self.events, **self.strat_params_dict)
        self.portfolio_cls = portfolio
        self.portfolio = account = portfolio(feed, self.events, config)
        self.execution_handler_cls = execution_handler
        self.execution_handler = execution_handler(self.events, feed, account, config)
        account.execution_handler = self.execution_handler

    def _publish_updates(self):
        for change in self.portfolio.pop_order_updates():
            order = change.order
            self._update_records.append(dict(
                order_id=order.order_id, symbol=order.symbol, datetime=change.datetime,
                status=change.status, reason=change.reason,
            ))
            self.events.notify(self.strategy.on_order_update, change)
            logger.debug("%s %s %s", order.order_id, change.status, change.reason)

    def _open(self, event):
        # Release every split reservation before matching the first pending order.
        actions = getattr(self.data_handler, "current_actions", {})
        account = self.portfolio
        venue = self.execution_handler
        changes = account.apply_corporate_actions(event.datetime, actions) if actions else ()
        splits = {symbol for symbol, (_, ratio) in actions.items() if ratio != 1}
        if splits:
            for cancellation in venue.cancel_for_splits(event.datetime, splits):
                account.apply_order_update(cancellation)
        account.mark_to_market("open")
        for change in changes:
            self._action_records.append(asdict(change))
            self.events.notify(self.strategy.on_corporate_action, change)
        if actions:
            self._publish_updates()

        # Resume the execution generator only after the ledger and strategy agree.
        for outcome in venue.on_market(event):
            if isinstance(outcome, OrderUpdate):
                account.apply_order_update(outcome)
            elif isinstance(outcome, FillEvent):
                self.events.put(outcome)
                fill = self.events.take("FILL")
                if not account.update_fill(fill):
                    continue
                self.fills += 1
                self.events.notify(self.strategy.on_fill, fill)
            else:
                raise TypeError("execution outcome must be FillEvent or OrderUpdate")
            self._publish_updates()

    def _accept_signal(self, signal):
        if signal.strategy_id != self.strategy.strategy_id:
            raise ValueError("v1 supports one strategy_id per backtest")
        if isinstance(signal, TargetWeightsEvent):
            self._signal_records.extend(
                dict(strategy_id=signal.strategy_id, datetime=signal.datetime,
                     symbol=symbol, signal_type="TARGET", target_weight=weight)
                for symbol, weight in signal.targets
            )
        elif isinstance(signal, ShareChangeEvent):
            self._signal_records.append(dict(signal_type=signal.signal_type, **asdict(signal)))
        else:
            self._signal_records.append(asdict(signal))
        self.signals = len(self._signal_records)
        self.portfolio.update_signal(signal)
        self._publish_updates()

    def _handle_market(self, event):
        feed = self.data_handler
        if self._contracts is not None:
            observed = getattr(feed, "observed", self.config.symbol_list)
            feed.current_contracts = self._contracts.advance(event.datetime, observed)
        if not feed.trading_enabled:
            self.strategy.calculate_signals(event)
            if not self.events.empty():
                raise ValueError("signals only allowed at trading close, not warmup")
            return

        self._open(event)
        if not self.events.empty():
            raise ValueError("unexpected queued events during opening execution")
        self.portfolio.mark_to_market("close")
        self.strategy.calculate_signals(event)
        # Orders accumulate behind this close's signals. Never dispatch recursively.
        for _ in range(self.events.qsize()):
            self._accept_signal(self.events.take("SIGNAL"))
        for _ in range(self.events.qsize()):
            self.execution_handler.execute_order(self.events.take("ORDER"))
            self.orders += 1
        self.portfolio.update_timeindex(event)

    def _drain_events(self):
        if self.events.qsize() != 1:
            raise ValueError("Expected a single published market event")
        event = self.events.take("MARKET")
        if event.datetime != self.data_handler.current_datetime:
            raise ValueError("Market event must match the published bar")
        self._handle_market(event)
        if not self.events.empty():
            raise ValueError("unexpected queued events at session end")

    def _run_backtest(self):
        feed, account = self.data_handler, self.portfolio
        while feed.update_bars():
            self._drain_events()
            if self.config.heartbeat:
                time.sleep(self.config.heartbeat)
        for change in self.execution_handler.cancel_pending(feed.current_datetime):
            account.apply_order_update(change)
            self._publish_updates()
        if not self.events.empty():
            raise ValueError("strategy callbacks must not enqueue events")
        # Replace only the reservation fields on the existing final close.
        reserved = account.reserved_cash
        account.all_holdings[-1].update(reserved_cash=reserved,
                                        available_cash=account.current_holdings["cash"] - reserved)

    def _output_performance(self):
        equity = self.portfolio.create_equity_curve_dataframe()
        metrics = self.portfolio.output_summary_stats()
        metadata = {
            "engine_version": __version__,
            "python_components": {"data": self.data_handler_cls.__name__,
                                  "strategy": self.strategy_cls.__name__,
                                  "portfolio": self.portfolio_cls.__name__,
                                  "execution": self.execution_handler_cls.__name__},
            "library_versions": {"pandas": pd.__version__, "numpy": np.__version__},
            "config": self.config.to_dict(), "strategy_params": self.strat_params_dict,
            "data": self.data_handler.metadata,
            "counts": {"signals": self.signals, "orders": self.orders, "fills": self.fills},
            "semantics": {
                "fill": ("next session open or cancellation, plus adverse slippage"
                         if self.config.alignment == "union" else "next common bar open plus adverse slippage"),
                "snapshot": "bar close after prior fills and new order submission",
                "initial_row": "first trading bar timestamp minus one nanosecond; not a market observation",
                "end": "cancel pending orders; value open positions at final close; no forced liquidation",
                "corporate_actions": "credit prior shares on event day before open, then split; "
                                     "cancel pending split orders; reject fractional shares",
                "account": "single-currency long-only cash; no borrow model",
            },
        }
        if self._contracts is not None:
            from importlib.metadata import version

            metadata["instruments"] = self._contracts.records
            metadata["library_versions"]["exchange_calendars"] = version("exchange-calendars")
        signal_columns = ["strategy_id", "symbol", "datetime", "signal_type", "strength"]
        if any("target_weight" in row for row in self._signal_records):
            signal_columns.append("target_weight")
        if any("shares" in row for row in self._signal_records):
            signal_columns.append("shares")
        return BacktestResult(
            equity.copy(), pd.DataFrame(self.portfolio.all_positions).set_index("datetime"),
            self.portfolio.orders_dataframe(),
            pd.DataFrame(self.portfolio.fills, columns=["fill_id", "order_id", "strategy_id", "timeindex",
                         "symbol", "exchange", "quantity", "direction", "fill_price", "commission"]),
            pd.DataFrame(self._signal_records, columns=signal_columns),
            pd.DataFrame(self._update_records, columns=["order_id", "symbol", "datetime", "status", "reason"]),
            metrics, metadata,
            pd.DataFrame(self._action_records, columns=["datetime", "symbol", "shares_before",
                         "shares_after", "div_cash", "split_factor", "cash_credit"]),
            rebalances=pd.DataFrame([asdict(row) for row in getattr(self.portfolio, "rebalances", [])]),
            session_status=pd.DataFrame(getattr(self.data_handler, "session_records", [])),
        )

    def simulate_trading(self):
        if self._has_run:
            raise RuntimeError("Backtest instances are single-use; create a new one for each run")
        self._has_run = True
        self._run_backtest()
        return self._output_performance()
