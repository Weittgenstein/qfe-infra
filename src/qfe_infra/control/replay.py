"""Close-only control adapter for the Lab's cash equity event engine."""
from dataclasses import dataclass, replace
from math import expm1

import numpy as np
import pandas as pd

from ..backtest import Backtest
from ..comparison.audit import reconcile
from ..config import BacktestConfig
from ..portfolio import Portfolio
from ..result import BacktestResult
from ..strategy import Strategy
from ..universe import MarketPanel
from .market import Limits, Market, Observation


def _decide(policy, state, config, rate):
    action = Limits().check(policy(state), state)
    if max(action.weights) > config.max_position_weight:
        raise ValueError("Target exceeds account weight limit")
    # Do not promise consumption funded by an unconfirmed sale or dividend.
    available = state.cash * (1 + min(0., expm1(rate/config.periods_per_year)))
    if action.withdrawal > available + 1e-8:
        raise ValueError("Withdrawal exceeds unencumbered cash")
    return action


class _Account(Portfolio):
    pending_withdrawal = 0.

    @property
    def reserved_cash(self):
        return super().reserved_cash + self.pending_withdrawal

    def _submit_targets(self, event):
        # Size on post-withdrawal NAV. The reservation already reduces buying power.
        nav = self.current_holdings["total"]
        self.current_holdings["total"] = nav-self.pending_withdrawal
        try:
            super()._submit_targets(event)
        finally:
            self.current_holdings["total"] = nav


class _Strategy(Strategy):
    def calculate_signals(self, event):
        if not self.bars.trading_enabled:
            return
        book = self.account
        i = len(self.ledger)-1
        state = Observation(i/book.config.periods_per_year,
                            tuple(self.bars.get_latest_bar_value(s, "close") for s in self.symbol_list),
                            tuple(book.current_positions[s] for s in self.symbol_list),
                            book.current_holdings["cash"])
        if not np.isclose(state.wealth, book.current_holdings["total"], rtol=1e-12, atol=1e-8):
            raise ArithmeticError("Unreconciled decision state")
        if i == self.horizon:
            return
        action = _decide(self.policy, state, book.config, self.rate)
        book.pending_withdrawal = action.withdrawal
        rebalance = i % self.every == 0
        row = self.ledger[-1]
        row.update(requested=action.withdrawal, rebalance=rebalance)
        weights = dict(zip(self.symbol_list, action.weights, strict=True))
        row.update({f"target_{s}": v for s, v in weights.items()})
        if rebalance:
            self.emit_targets(weights)


class _Engine(Backtest):
    def _handle_market(self, event):
        if self.data_handler.trading_enabled:
            account, strategy = self.portfolio, self.strategy
            cash = account.current_holdings["cash"]
            interest = cash * expm1(strategy.rate/self.config.periods_per_year) if strategy.ledger else 0.
            amount = account.pending_withdrawal
            account.pending_withdrawal = 0.
            account.current_holdings["cash"] += interest-amount
            strategy.ledger.append(dict(datetime=event.datetime, interest=interest, withdrawal=amount,
                                        requested=0., rebalance=False))
        super()._handle_market(event)

    def _run_backtest(self):
        super()._run_backtest()
        # A data cutoff cannot settle a withdrawal intended for a missing later open.
        book = self.portfolio
        book.pending_withdrawal = 0.
        book.all_holdings[-1].update(reserved_cash=book.reserved_cash,
                                     available_cash=book.current_holdings["cash"]-book.reserved_cash)


@dataclass(frozen=True)
class PolicyReplay:
    result: BacktestResult
    ledger: pd.DataFrame


def replay_policy(config: BacktestConfig, market: Market, policy, *, horizon_steps: int,
                  every: int = 1) -> PolicyReplay:
    """Check the daily account independently. One financing interval per subsequent bar."""
    if (config.data_format != "standard" or config.alignment == "union"
            or len(config.symbol_list) != len(market.drift)):
        raise ValueError("Expected aligned daily equities in market order")
    if type(every) is not int or every < 1 or type(horizon_steps) is not int or horizon_steps < 1:
        raise ValueError("Invalid policy schedule")
    engine = _Engine(config, portfolio=_Account, strategy=_Strategy)
    count = engine.data_handler.metadata["trading_bars"]
    if count > horizon_steps+1:
        raise ValueError("Configure end_date at or before the contractual horizon")
    strategy = engine.strategy
    strategy.account, strategy.policy = engine.portfolio, policy
    strategy.ledger, strategy.every = [], every
    strategy.rate, strategy.horizon = market.rate, horizon_steps
    result = engine.simulate_trading()
    result.policy_flows = pd.DataFrame(strategy.ledger).set_index("datetime")
    result.metadata["policy_account"] = dict(rate=market.rate, every=every, horizon_steps=horizon_steps,
                                            truncated=count <= horizon_steps,
                                            unsettled=result.policy_flows.requested.iloc[-1],
                                            clock="one close-to-open period per bar after the first",
                                            returns="NAV change after withdrawals")
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    return PolicyReplay(result, reconcile(result, panel))


def _fractional(config, panel, days, market, policy, horizon, every):
    """Ideal next-open resizing of a previously chosen target with fractional shares."""
    symbols = list(config.symbol_list)
    def values(name):
        return panel.history(name, as_of=days[-1]).loc[days, symbols].to_numpy()

    opens, closes = values("open"), values("close")
    splits, dividends = values("split_factor"), values("div_cash")
    shares = np.zeros(len(symbols))
    cash = config.initial_capital
    paid = 0.
    for i in range(len(days)):
        if i:
            cash += cash*expm1(market.rate/config.periods_per_year) - action.withdrawal
            paid += action.withdrawal
            cash += shares @ dividends[i]
            shares *= splits[i]
            if (i-1) % every == 0:
                nav = cash + shares @ opens[i]
                shares = nav*np.asarray(action.weights)/opens[i]
                cash = nav - shares @ opens[i]
        state = Observation(i/config.periods_per_year, tuple(closes[i]), tuple(shares), cash)
        if i < horizon:
            action = _decide(policy, state, config, market.rate)
    return state.wealth, paid


def attribute_policy(config, market, policy_factory, *, horizon_steps, every):
    """Sequential counterfactuals. Each run receives its own fresh feedback policy."""
    free = replace(config, minimum_commission=0., commission_per_share=0., slippage_bps=0.)
    def actual(cfg):
        run = replay_policy(cfg, market, policy_factory(), horizon_steps=horizon_steps, every=every)
        return run.ledger

    charged = actual(config)
    uncharged = actual(free)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    rows = [_fractional(config, panel, charged.index, market, policy_factory(), horizon_steps, freq)
            for freq in (1, every)]
    rows += [(book.total.iloc[-1], book.withdrawal.sum()) for book in (uncharged, charged)]
    frames = pd.DataFrame(rows, columns=["terminal_nav", "consumed"],
                          index=["daily_fractional", "frequency", "execution", "costs"])
    frames["nav_gap"] = frames.terminal_nav.diff().fillna(0.)
    frames["consumption_gap"] = frames.consumed.diff().fillna(0.)
    return frames
