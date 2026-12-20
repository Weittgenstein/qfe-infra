"""Cash-equity replay with dated positions and per-order reservations."""

from fractions import Fraction
from math import floor, isfinite

import pandas as pd

from .allocation import plan_target_orders
from .allocation.turnover import RebalanceRecord
from .event import CorporateActionUpdate, OrderEvent, OrderUpdate, ShareChangeEvent, TargetWeightsEvent
from .performance import summary_stats


class Portfolio:
    """One position vector, a marked cash book and the last update of each order."""

    def __init__(self, bars, events, config):
        self.config = config
        self.bars, self.events = bars, events
        self.symbol_list = bars.symbol_list
        self.initial_capital = config.initial_capital
        self.start_date = bars.first_trading_datetime - pd.Timedelta(1, "ns")
        self._marks = dict.fromkeys(self.symbol_list, 0.)
        self.current_positions = dict.fromkeys(self.symbol_list, 0)
        self.current_holdings = self.construct_current_holdings()
        self._reservations = {}
        self._orders: dict[str, OrderUpdate] = {}
        self._pending = set()
        self._next_order_id = 1
        self._fills_by_id = {}
        self._rebalance_by_order = {}
        self.rebalances = []
        self.order_updates = []
        self.fills = []
        self.execution_handler = None
        self.all_holdings = self.construct_all_holdings()
        self.all_positions = self.construct_all_positions()

    def construct_current_holdings(self):
        account = dict.fromkeys(self.symbol_list, 0.)
        account.update(cash=self.initial_capital, commission=0., total=self.initial_capital)
        return account

    def construct_all_positions(self):
        return [dict(datetime=self.start_date, **self.current_positions)]

    def construct_all_holdings(self):
        return [self._snapshot(self.start_date, 0.)]

    def _snapshot(self, timestamp, reserved):
        return dict(datetime=timestamp, **self.current_holdings,
                    reserved_cash=reserved, available_cash=self.current_holdings["cash"] - reserved)

    @property
    def reserved_cash(self):
        return sum(self._reservations.values())

    def _revalue(self):
        account = self.current_holdings
        for symbol, shares in self.current_positions.items():
            account[symbol] = self._marks[symbol] * shares
        account["total"] = account["cash"] + sum(account[s] for s in self.symbol_list)

    def apply_corporate_actions(self, timestamp, actions):
        # Stage the whole basket before committing a single credit or share.
        postings = []
        balance = self.current_holdings["cash"]
        for symbol, (dividend, ratio) in actions.items():
            prior = self.current_positions[symbol]
            adjusted = Fraction(ratio) * prior
            if adjusted.denominator != 1:
                raise ValueError(f"{symbol}: fractional shares after split on {timestamp}")
            credit = float(dividend * prior)
            balance += credit
            postings.append(CorporateActionUpdate(timestamp, symbol, prior, adjusted.numerator,
                                                  dividend, ratio, credit))
        self.current_holdings["cash"] = balance
        self.current_positions.update((entry.symbol, entry.shares_after) for entry in postings)
        return postings

    def mark_to_market(self, field="close"):
        observed = self.bars.observed if self.config.alignment == "union" else None
        for symbol in self.symbol_list:
            if observed is None or symbol in observed:
                self._marks[symbol] = self.bars.get_latest_bar_value(symbol, field)
        self._revalue()

    def update_timeindex(self, event):
        stamp = event.datetime
        if self.all_holdings[-1]["datetime"] >= stamp:
            raise ValueError("snapshot timestamps must be strictly increasing")
        self.mark_to_market("close")
        self.all_holdings.append(self._snapshot(stamp, self.reserved_cash))
        self.all_positions.append(dict(datetime=stamp, **self.current_positions))

    def order_status(self, order_id):
        return self._orders[order_id].status

    def _record_update(self, update):
        order = update.order
        self._orders[order.order_id] = update
        if update.status == "SUBMITTED":
            self._pending.add(order.symbol)
        else:
            self._pending.discard(order.symbol)
            self._reservations.pop(order.order_id, None)
        self.order_updates.append(update)

    def apply_order_update(self, update):
        if update.status not in ("CANCELLED", "REJECTED"):
            raise ValueError("external updates may only reject or cancel pending orders")
        previous = self._orders[update.order.order_id]
        if previous.status != "SUBMITTED":
            raise ValueError("cannot terminate an order that is not pending")
        if previous.order != update.order:
            raise ValueError("order update conflicts with submitted order")
        self._record_update(update)

    def pop_order_updates(self):
        batch = self.order_updates
        self.order_updates = []
        return batch

    def check_order(self, order, price, commission):
        """Project the trade against fixed marks and all other reservations."""
        symbol = order.symbol
        if symbol not in self.current_positions:
            return "unknown symbol"
        held = self.current_positions[symbol]
        delta = order.quantity if order.direction == "BUY" else -order.quantity
        gross = delta * price
        if price <= 0 or not isfinite(gross) or not isfinite(commission):
            raise ValueError("Execution price or commission overflow")
        if delta % self.config.lot_size and delta != -held:
            return "quantity violates lot_size"
        if held + delta < 0:
            return "short selling is not supported in cash-only v1"

        cash = self.current_holdings["cash"]
        locked = self.reserved_cash - self._reservations.get(order.order_id, 0.)
        if delta < 0:
            balance = cash - gross - commission
            if not isfinite(balance):
                raise ValueError("Sell balance overflow")
            if balance < locked - 1e-8:
                return "insufficient cash to cover sell commission and reservations"
            return ""
        if not isfinite(gross + commission):
            raise ValueError("Purchase cost overflow")
        if gross + commission > cash - locked + 1e-8:
            return "insufficient available cash at proposed execution price"
        mark = self._marks[symbol]
        nav = self.current_holdings["total"] - commission - delta * (price - mark)
        value = (held + delta) * mark
        if not isfinite(nav) or not isfinite(value):
            raise ValueError("Projected valuation overflow")
        if nav <= 0 or value > nav * self.config.max_position_weight + 1e-8:
            return "max_position_weight exceeded"
        return ""

    def generate_naive_order(self, signal):
        """Translate a directional signal or signed request into a full-fill order."""
        symbol = signal.symbol
        if symbol not in self.current_positions:
            raise ValueError(f"unknown signal symbol: {symbol}")
        if signal.datetime != self.bars.current_datetime:
            raise ValueError("signal timestamp must equal current simulated bar")
        if symbol in self._pending:
            return None
        held = self.current_positions[symbol]
        if isinstance(signal, ShareChangeEvent):
            if self.config.max_turnover is not None:
                raise ValueError("max_turnover requires target weights")
            change = signal.shares
        elif signal.signal_type == "EXIT":
            change = -held
        elif signal.signal_type == "LONG" and held:
            return None
        else:
            lot = self.config.lot_size
            lots = floor(self.config.base_quantity * signal.strength / lot)
            if lots == 0:
                raise ValueError("signal strength produces zero quantity after lot rounding")
            change = lot * lots * (1 if signal.signal_type == "LONG" else -1)
        if change:
            return self._new_order(signal, symbol, abs(change), "BUY" if change > 0 else "SELL")
        return None

    def _new_order(self, signal, symbol, quantity, direction):
        order = OrderEvent(
            f"order-{self._next_order_id:06d}", signal.strategy_id, symbol,
            signal.datetime, "MKT", quantity, direction
        )
        self._next_order_id += 1
        return order

    def update_signal(self, event):
        if not self.bars.trading_enabled:
            raise ValueError("trading signals during warmup are not allowed")
        if isinstance(event, TargetWeightsEvent):
            self._submit_targets(event)
            return
        order = self.generate_naive_order(event)
        if order is None:
            return
        if hasattr(self.bars, "close_blocker"):
            reason = self.bars.close_blocker(order.symbol, order.direction)
            if reason:
                self._record_update(OrderUpdate(order, "REJECTED", event.datetime, reason))
                return
        price = self.execution_handler.estimate_price(self._marks[order.symbol], order.direction)
        fee = self.execution_handler.calculate_commission(order.quantity)
        reason = "short signals are not supported in cash-only v1" if event.signal_type == "SHORT" else self.check_order(order, price, fee)
        if reason:
            self._record_update(OrderUpdate(order, "REJECTED", event.datetime, reason))
            return
        self._submit(order, price * order.quantity + fee if order.direction == "BUY" else 0)

    def _submit_targets(self, event):
        if event.datetime != self.bars.current_datetime:
            raise ValueError("target timestamp must equal current simulated bar")
        pending = self._pending.copy()
        if self.config.alignment == "union":
            for symbol, weight in event.targets:
                if symbol in self.current_positions:
                    target = weight * self.current_holdings["total"]
                    direction = "BUY" if target > self.current_holdings[symbol] else "SELL"
                    if self.bars.close_blocker(symbol, direction):
                        pending.add(symbol)
        available = self.current_holdings["cash"] - self.reserved_cash
        trades = plan_target_orders(
            dict(event.targets), positions=self.current_positions, marks=self._marks,
            equity=self.current_holdings["total"], available_cash=available, pending=pending,
            config=self.config, execution=self.execution_handler,
        )
        batch = RebalanceRecord.from_plan(event, self.current_holdings, self._marks, trades)
        self.rebalances.append(batch)
        for trade in trades:
            order = self._new_order(event, trade.symbol, trade.quantity, trade.direction)
            self._rebalance_by_order[order.order_id] = batch
            # Reserve only cash already on hand. A purchase relying on sale
            # proceeds must pass the ordinary cash check at the actual open.
            reserve = min(max(0.0, available), max(0.0, -trade.cash_change))
            available -= reserve
            self._submit(order, reserve)

    def _submit(self, order, reserve):
        if reserve:
            self._reservations[order.order_id] = reserve
        self._record_update(OrderUpdate(order, "SUBMITTED", order.datetime))
        self.events.put(order)

    @staticmethod
    def _delta(fill):
        return fill.quantity if fill.direction == "BUY" else -fill.quantity

    def update_positions_from_fill(self, fill):
        self.current_positions[fill.symbol] += self._delta(fill)

    def update_holdings_from_fill(self, fill):
        account = self.current_holdings
        debit = fill.fill_price * self._delta(fill) + fill.commission
        account.update(cash=account["cash"] - debit,
                       commission=account["commission"] + fill.commission)
        self._revalue()

    def _validate_fill(self, fill):
        previous = self._orders.get(fill.order_id)
        if previous is None:
            raise ValueError("fill refers to unknown order")
        if previous.status != "SUBMITTED":
            raise ValueError("fill refers to a terminal order")
        order = previous.order
        if (order.symbol, order.strategy_id, order.direction, order.quantity) != (
                fill.symbol, fill.strategy_id, fill.direction, fill.quantity):
            raise ValueError("fill must exactly match order; partial fills are not supported")
        if not order.datetime < fill.timeindex == self.bars.current_datetime:
            raise ValueError("fill must be at a later, currently published bar")
        reason = self.check_order(order, fill.fill_price, fill.commission)
        if reason:
            raise ValueError(f"invalid fill: {reason}")
        return order

    def update_fill(self, event):
        seen = self._fills_by_id.get(event.fill_id)
        if seen is not None:
            if seen != event:
                raise ValueError("conflicting duplicate fill_id")
            return False

        order = self._validate_fill(event)
        batch = self._rebalance_by_order.get(order.order_id)
        if batch is not None:
            batch.record_fill(event, self.bars.get_latest_bar_value(order.symbol, "open"))
        self.update_positions_from_fill(event)
        # A fill changes cash and inventory. Revalue at the common market marks.
        self.update_holdings_from_fill(event)
        self._record_update(OrderUpdate(order, "FILLED", event.timeindex))
        self.fills.append(vars(event).copy())
        self._fills_by_id[event.fill_id] = event
        return True

    def create_equity_curve_dataframe(self):
        curve = pd.DataFrame(self.all_holdings).set_index("datetime")
        curve["returns"] = curve.total.pct_change(fill_method=None).fillna(0.0)
        curve["equity_curve"] = curve.total / self.initial_capital
        curve["drawdown"] = 1.0 - curve.equity_curve / curve.equity_curve.cummax()
        self.equity_curve = curve
        return curve

    def output_summary_stats(self):
        return summary_stats(self.equity_curve, self.config.periods_per_year)

    def orders_dataframe(self):
        columns = ["order_id", "strategy_id", "symbol", "datetime", "order_type", "quantity",
                   "direction", "status", "updated_at", "reason"]
        rows = [dict(**vars(latest.order), status=latest.status, updated_at=latest.datetime,
                     reason=latest.reason) for latest in self._orders.values()]
        return pd.DataFrame(rows, columns=columns)
