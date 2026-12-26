"""Synthetic solver checks and an event-driven replay on synthetic or archived bars."""
import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy

from qfe_infra import BacktestConfig
from qfe_infra.reports import save_tables
from qfe_infra.control import (Market, Preferences, attribute_policy, merton, replay_policy,
                                  solve_costs, solve_income, solve_opportunity)
from qfe_infra.universe import MarketPanel


def study(directory, symbol, source, horizon):
    market = Market(.02, [.06], [[.04]])
    pref = Preferences(2, .04, .04)
    config = BacktestConfig(directory, (symbol,), slippage_bps=5)
    def factory():
        def policy(state):
            dt = 1/config.periods_per_year
            return merton(market, pref, remaining=horizon*dt-state.time, wealth=state.wealth).target(dt)
        return policy

    run = replay_policy(config, market, factory(), horizon_steps=horizon, every=5)
    result = run.result
    gaps = attribute_policy(config, market, factory, horizon_steps=horizon, every=5)
    if not np.isclose(gaps.terminal_nav.iloc[-1], run.ledger.total.iloc[-1], atol=1e-8, rtol=1e-12):
        raise ArithmeticError("Repeated replay diverged")
    summary = dict(source=source, market=asdict(market), preferences=asdict(pref), scipy=scipy.__version__,
                   numpy=np.__version__, account=result.metadata["policy_account"],
                   data_sha256=result.metadata["data"]["sources"][symbol]["sha256"],
                   commission=float(run.ledger.fees.sum()), consumed=float(run.ledger.withdrawal.sum()),
                   fills=len(result.fills), corporate_actions=len(result.corporate_actions),
                   max_nav_error=float(run.ledger.equity_error.abs().max()))
    opportunity = solve_opportunity(market, pref, horizon=2, loading=.12, reversion=.7,
                                    volatility=.8, correlation=-.6)
    bands = solve_costs([.8,1.3], [.5,.5], safe_gross=1., gamma=2., periods=4, cost=.01)
    income = []
    for rho in (-.8, 0., .8):
        solution = solve_income([.8,1.3], safe_gross=1., wealth=100., income=[10.,10.],
                                income_risk=.6, correlation=rho, liability=111., gamma=2., floor=5.)
        income.append(dict(correlation=rho, weight=solution.weights[0][0],
                           probability=solution.shortfall_probability, mean_shortfall=solution.mean_shortfall))
    tables = dict(opportunity=pd.DataFrame(dict(state=opportunity.states, myopic=opportunity.myopic,
                                                hedge=opportunity.hedging[-1], consumption=opportunity.propensity[-1])),
                  bands=pd.DataFrame([asdict(b) for b in bands.bands], index=range(1,5)),
                  income=pd.DataFrame(income), attribution=gaps, ledger=run.ledger, policy=result.policy_flows,
                  orders=result.orders, fills=result.fills, positions=result.positions,
                  actions=result.corporate_actions)
    return save_tables("outputs/policy_replay", summary, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=Path)
    cli.add_argument("--symbol", default="AAPL")
    cli.add_argument("--horizon", type=int, default=20)
    args = cli.parse_args()
    if args.snapshot:
        panel = MarketPanel.from_snapshot(args.snapshot)
        if args.symbol not in panel.symbols:
            cli.error("Symbol absent from snapshot")
        print(study(args.snapshot, args.symbol, "offline_snapshot", args.horizon))
    else:
        with TemporaryDirectory() as tmp:
            t = np.arange(21)
            op = 100 + t/2 + 3*np.sin(t)
            close = op + np.cos(t)
            pd.DataFrame(dict(datetime=pd.bdate_range("2024-01-02", periods=len(t)), open=op,
                              high=op+2, low=op-2, close=close, adj_close=close,
                              volume=10000)).to_csv(Path(tmp)/"DEMO.csv", index=False)
            print(study(tmp, "DEMO", "synthetic", args.horizon))
