"""Matched allocation comparisons and ex-post attribution from the booked ledger."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..comparison.study import account_summary
from ..ml.comparison import ModelComparison, compare_models
from .optimizer import Limits
from .replay import RiskReplay, _replay_verified


@dataclass
class RiskStudy:
    references: ModelComparison
    optimized: dict[str, RiskReplay]
    daily: pd.DataFrame
    summary: pd.DataFrame
    realized: pd.DataFrame


def realized_attribution(result):
    """Attribute net dollar P&L and realized annual volatility to individual symbols."""
    book = result.equity
    config = result.metadata["config"]
    pnl = book[list(config["symbol_list"])].diff().iloc[1:].copy()
    for action in result.corporate_actions.itertuples():
        pnl.at[action.datetime, action.symbol] += action.cash_credit
    for fill in result.fills.itertuples():
        principal = fill.fill_price * fill.quantity * (1 if fill.direction == "BUY" else -1)
        pnl.at[fill.timeindex, fill.symbol] -= principal + fill.commission
    if not np.allclose(pnl.sum(axis=1), book.total.diff().iloc[1:], atol=1e-8, rtol=1e-10):
        raise ValueError("Daily P&L attribution mismatch")
    returns = pnl.div(book.total.shift().iloc[1:], axis=0)
    aggregate = book.returns.iloc[1:]
    periods = config["periods_per_year"]
    vol = aggregate.std() * np.sqrt(periods)
    table = pnl.sum().rename("net_pnl").to_frame()
    table.index.name = "symbol"
    table["return_contribution"] = table.net_pnl / config["initial_capital"]
    table["volatility_contribution"] = np.nan
    if vol > 0:
        table["volatility_contribution"] = (
            (returns - returns.mean()).mul(aggregate - aggregate.mean(), axis=0).sum()
            * periods / ((len(returns) - 1) * vol))
    return table


def compare_risk(config, run, engine, *, weights, k, limits=Limits(), frequency="weekly",
                 min_factors=1, **options):
    """Audit the forecast once and replay all six independent accounts."""
    if limits.max_turnover is not None:
        turn = min(limits.max_turnover, config.max_turnover if config.max_turnover is not None else 1.)
        config = replace(config, max_turnover=turn)
    refs = compare_models(config, run, engine, weights=weights, k=k, frequency=frequency,
                          min_factors=min_factors, cash_reserve=1 - limits.budget,
                          max_weight=limits.max_weight)
    config = refs.model.config
    accounts = dict(model=refs.model.result, fixed=refs.references.strategy,
                    benchmark=refs.references.benchmark)
    audits = dict(model=refs.model.audit, fixed=refs.references.audits["strategy"],
                  benchmark=refs.references.audits["benchmark"])
    optimized = {}
    for method in ("min_variance", "risk_parity", "mean_variance"):
        replay = _replay_verified(config, run, engine, method=method, frequency=frequency,
                                  limits=limits, **options)
        optimized[method] = replay
        accounts[method], audits[method] = replay.result, replay.audit
    daily = pd.DataFrame(index=run.sessions)
    summary, realized = {}, {}
    for name, account in accounts.items():
        if (account.metadata["config"] != config.to_dict()
                or not account.equity.index[1:].equals(run.sessions)
                or not account.rebalances.datetime.equals(refs.model.result.rebalances.datetime)):
            raise ValueError("Unmatched account settings or dates")
        daily[name] = account.equity.equity_curve.iloc[1:] - 1
        summary[name] = account_summary(account, audits[name], config.periods_per_year)
        realized[name] = realized_attribution(account)
    return RiskStudy(refs, optimized, daily, pd.DataFrame(summary).T,
                     pd.concat(realized, names=["account", "symbol"]))
