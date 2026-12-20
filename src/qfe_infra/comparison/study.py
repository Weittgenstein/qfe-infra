"""Run a scored portfolio and an eligible-universe benchmark independently."""

from dataclasses import dataclass
from math import sqrt

import pandas as pd

from ..allocation import score_factors, top_k_weights
from ..backtest import Backtest
from ..factors import FactorEngine
from ..performance import create_sharpe_ratio
from ..result import BacktestResult
from ..strategies import PeriodicTargetStrategy
from ..universe import MarketPanel
from .audit import reconcile


@dataclass
class Comparison:
    strategy: BacktestResult
    benchmark: BacktestResult
    inputs: pd.DataFrame
    daily: pd.DataFrame
    summary: pd.DataFrame
    relative: dict
    audits: dict[str, pd.DataFrame]
    settings: dict


def replay_targets(config, targets, frequency):
    schedule = {day.isoformat(): row.to_dict() for day, row in targets.unstack().iterrows()}
    return Backtest(config, strategy=PeriodicTargetStrategy,
                    strat_params_dict=dict(schedule=schedule, frequency=frequency)).simulate_trading()


def _volatility(returns, periods):
    return float(returns.std() * sqrt(periods)) if len(returns) > 1 else None


def run_comparison(config, *, weights, k, frequency="weekly", min_factors=1,
                   min_history=1, cash_reserve=0., max_weight=None, research_panel=None):
    """Calculate close-only signals on a full grid, then replay both accounts."""
    if config.data_format != "standard":
        raise ValueError("Portfolio comparisons require standard daily data")
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, sessions=config.sessions,
                                 changes=config.universe_changes, min_history=min_history)
    if research_panel is not None:
        check_research_panel(panel, research_panel)
        panel = research_panel
    cutoff = config.end_date if config.end_date is not None else panel.sessions[-1]
    raw = FactorEngine(panel).compute(list(weights), as_of=cutoff, eligible_only=False)
    eligible = panel.to_long(as_of=cutoff).eligible
    scores = score_factors(raw, eligible=eligible, weights=weights, min_factors=min_factors)
    cap = config.max_position_weight if max_weight is None else max_weight
    if cap > config.max_position_weight:
        raise ValueError("Target cap exceeds account max_position_weight")
    targets = top_k_weights(scores.score, k, cash_reserve=cash_reserve, max_weight=cap)
    counts = eligible.groupby(level="datetime").transform("sum")
    equal = ((1 - cash_reserve) / counts.clip(lower=1)).clip(upper=cap).where(eligible, 0.)
    inputs = raw.join(scores).assign(eligible=eligible, target=targets, benchmark=equal)
    strategy = replay_targets(config, targets, frequency)
    benchmark = replay_targets(config, equal, frequency)
    if (not strategy.equity.index.equals(benchmark.equity.index)
            or not strategy.rebalances.datetime.equals(benchmark.rebalances.datetime)):
        raise ValueError("Replay calendars or decision dates differ")

    daily = pd.DataFrame(index=strategy.equity.index[1:])
    audits, summary = {}, {}
    periods = config.periods_per_year
    for name, result in (("strategy", strategy), ("benchmark", benchmark)):
        audits[name] = reconcile(result, panel)
        book = result.equity.iloc[1:]
        daily[name] = book.equity_curve - 1
        daily[f"{name}_return"] = book.returns
        daily[f"{name}_drawdown"] = book.drawdown
        summary[name] = account_summary(result, audits[name], periods)
    daily["active_return"] = daily.strategy_return - daily.benchmark_return
    daily["excess"] = daily.strategy - daily.benchmark
    relative = dict(excess_return=float(daily.excess.iloc[-1]),
                    tracking_error=_volatility(daily.active_return, periods),
                    information_ratio=create_sharpe_ratio(daily.active_return, periods))
    settings = dict(factors=raw.attrs["factors"], scoring=scores.attrs["scoring"],
                    allocation=targets.attrs["allocation"], frequency=frequency,
                    panel=panel.metadata, config=config.to_dict())
    return Comparison(strategy, benchmark, inputs, daily, pd.DataFrame(summary).T,
                      relative, audits, settings)


def account_summary(result, audit, periods):
    log = result.rebalances
    returns = result.equity.returns.iloc[1:]
    return dict(**result.metrics, annual_volatility=_volatility(returns, periods),
                decisions=len(log), fills=len(result.fills),
                turnover=log.filled_turnover.sum(), slippage=log.slippage.sum(),
                stale_days=int(audit.stale_value.gt(0).sum()))


def check_research_panel(source, panel):
    """Ensure enrichment has preserved prices, sessions and universe decisions."""
    if (panel.symbols != source.symbols or not source.sessions.equals(panel.sessions)
            or source.metadata["sources"] != panel.metadata["sources"]):
        raise ValueError("Research panel differs from replay data")
    last = source.sessions[-1]
    for field in ("member", "suspended", "delisted", "eligible"):
        if not source.history(field, as_of=last).equals(panel.history(field, as_of=last)):
            raise ValueError("Research universe differs from replay data")
