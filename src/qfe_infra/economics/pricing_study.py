"""CE7. Equilibrium checks and Phase 12 evaluation on dated realizations."""
from datetime import date

import numpy as np
import pandas as pd

from ..asset_pricing.kernels import compare_kernels
from ..datasets.calendar import expected_sessions
from ..universe import MarketPanel
from .equilibrium import tree_study, tree_table
from .exchange import exchange_study, exchange_table
from .structural import require


def claim_returns(tree):
    """One-period state-contingent claims, each in zero net supply."""
    news = np.array([-1., -1., 1., 1.])
    shock = np.array([-1., 1., -1., 1.])
    payoffs = dict(growth=tree.growth**3, news=1+.1*news, interaction=1+.15*news*shock)
    gross = {}
    for name, payoff in payoffs.items():
        price = tree.mean(tree.sdf*payoff)
        gross[name] = payoff/price[:, None]
        require(np.max(abs(tree.mean(tree.sdf*gross[name])-1)) < 1e-11, "Claim pricing failed")
    return gross


def sample_tree(tree, dates, seed):
    """Draw consecutive physical transitions. The extra claims are in zero net supply."""
    gross = claim_returns(tree)
    rng = np.random.default_rng(seed)
    i = 0
    records = []
    for _ in dates:
        k = rng.choice(4, p=tree.probability[i])
        records.append(dict(state=i, branch=k, sdf=tree.sdf[i, k], safe=tree.safe[i],
                            market=tree.gross[i, k]-tree.safe[i],
                            **{name: x[i, k]-tree.safe[i] for name, x in gross.items()}))
        i = k//2
    return pd.DataFrame(records, index=dates)


def _historical(snapshot, fred):
    from .structural_study import _releases
    from .study import END, archived_gdp

    panel = MarketPanel.from_snapshot(snapshot)
    dates = expected_sessions("XNAS", date(2022, 3, 31), date(2024, 12, 31))
    calendar = pd.DatetimeIndex(sorted(dates), tz="UTC")
    prices = panel.history("returns", as_of=calendar[-1]).reindex(calendar)
    require(not prices[["AAPL", "MSFT", "AMZN"]].isna().any().any(), "Incomplete equity calendar")
    quarters = calendar.tz_localize(None).to_period("Q")
    returns = (1+prices).groupby(quarters).prod().iloc[1:]-1
    rows, source = archived_gdp([fred], END, growth_only=True)
    labels = _releases(rows, pd.Timestamp(END)).loc[returns.index]
    # Leave 2023Q4 between estimation and evaluation so the last training release is public.
    keep = returns.index != pd.Period("2023Q4")
    returns = returns.loc[keep].copy()
    labels = labels.loc[keep]
    require(labels.known.iloc[5] < pd.Timestamp("2024-01-01T00:00Z"), "Late training release")
    returns.index = calendar[~quarters.duplicated(keep="last")][1:][keep].rename("date")
    returns["sdf"] = .985*np.exp(-5*labels.log_growth.to_numpy()/400)
    returns["first_release"] = labels.known.to_numpy()
    returns["revision"] = labels.revision.to_numpy()
    returns["growth"] = labels.value.to_numpy()
    summary, tables = compare_kernels(returns[["MSFT", "AMZN"]], returns[["AAPL"]], returns.sdf,
                                      train_end=returns.index[5], holdout=["AMZN"])
    summary.update(source=source, panel=panel.metadata, cash_return=0., skipped="2023Q4",
                   proxy="Real GDP first release for consumption, fixed price level", gamma=5., beta=.985)
    return summary, dict(sample=returns, **tables)


def equilibrium_study(*, snapshot=None, fred=None, **runtime):
    require((snapshot is None) == (fred is None), "Supply both equity snapshot and GDP archive")
    representative, trees = tree_study(**runtime)
    heterogeneous, exchange = exchange_study(**runtime)
    dates = pd.date_range("1800-01-01", periods=800, freq="QS", tz="UTC", name="date")
    sample = sample_tree(trees["recursive"], dates, 707)
    evaluation, diagnostics = compare_kernels(sample[["growth", "news", "interaction"]], sample[["market"]],
                                               sample.sdf, train_end=dates[559], holdout=["interaction"], lags=3)
    summary = dict(representative=representative, heterogeneous=heterogeneous,
                   synthetic=dict(seed=707, time="synthetic quarter labels", **evaluation))
    tables = dict(branches=tree_table(trees), portfolios=exchange_table(exchange), sample=sample, **diagnostics)
    if snapshot is not None:
        summary["historical"], historical = _historical(snapshot, fred)
        tables.update({"historical_"+key: table for key, table in historical.items()})
    return summary, tables
