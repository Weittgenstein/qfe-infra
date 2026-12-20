"""Bridge audited out-of-sample forecasts to periodic target orders."""

from dataclasses import dataclass, replace

import pandas as pd

from ..allocation import top_k_weights
from ..comparison import reconcile
from ..comparison.study import check_research_panel, replay_targets
from ..config import BacktestConfig
from ..result import BacktestResult
from ..universe import MarketPanel
from .archive import audit_forecast


@dataclass
class ModelReplay:
    config: BacktestConfig
    targets: pd.Series
    result: BacktestResult
    audit: pd.DataFrame


def forecast_config(config, run, engine):
    """Validate the exact forecast source, universe and replay window."""
    panel = engine.panel
    if (config.alignment != "union" or config.symbol_list != panel.symbols
            or (config.sessions is not None and not panel.sessions.equals(pd.DatetimeIndex(config.sessions)))):
        raise ValueError("Expected matching union calendar and symbols")
    first, last = run.sessions[0], run.sessions[-1]
    if ((config.start_date is not None and config.start_date != first)
            or (config.end_date is not None and config.end_date != last)):
        raise ValueError("Replay dates must match the out-of-sample period")
    config = replace(config, sessions=panel.sessions, start_date=first, end_date=last)
    source = MarketPanel.from_csv(config.csv_dir, config.symbol_list, sessions=config.sessions,
                                  changes=config.universe_changes,
                                  min_history=panel.metadata["min_history"])
    check_research_panel(source, panel)
    audit_forecast(run, engine)
    return config


def replay_forecast(config, run, engine, *, k, frequency="weekly", cash_reserve=0.,
                    max_weight=None):
    """Restrict the account to the forecast calendar and make every exit explicit."""
    config = forecast_config(config, run, engine)
    panel = engine.panel
    cap = config.max_position_weight if max_weight is None else max_weight
    if cap > config.max_position_weight:
        raise ValueError("Target cap exceeds account max_position_weight")
    grid = pd.MultiIndex.from_product([run.sessions, panel.symbols], names=["datetime", "symbol"])
    scores = run.predictions.prediction.reindex(grid)
    targets = top_k_weights(scores, k, cash_reserve=cash_reserve, max_weight=cap)
    result = replay_targets(config, targets, frequency)
    if not result.equity.index[1:].equals(run.sessions):
        raise ValueError("Unexpected model account calendar")
    return ModelReplay(config, targets, result, reconcile(result, panel))
