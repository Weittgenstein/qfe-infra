"""Audit mean uncertainty, trading bills and a terminal income shortfall."""
import argparse

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.control.income import solve_income
from qfe_infra.control.income_grid import income_grid
from qfe_infra.risk.funding import funding_plan
from qfe_infra.risk.posterior import black_litterman, factor_risk, shrink_covariance


def study(*, convex=False):
    rng = np.random.default_rng(49)
    days = pd.bdate_range("2022-01-03", periods=260, tz="UTC")
    names = list("ABCD")
    f = pd.DataFrame(rng.normal(0., [.012, .007], (260, 2)), days, ["market", "style"])
    b = np.array([[1., .3], [.8, -.4], [1.5, -.5], [.6, .8]])
    ret = pd.DataFrame(f.to_numpy() @ b.T + rng.normal(0., .01, (260, 4)), days, names)
    ret.loc[days[:52], "D"] = np.nan
    # Inputs arrive one day after the observation. Forecast horizon is one year.
    clock = dict(known=days.to_series()+pd.Timedelta(days=1), as_of=days[-1])
    estimate = factor_risk(ret, f, **clock)
    cov, intensity, common = shrink_covariance(ret, **clock)
    views = pd.DataFrame([[1., -1., 0., 0.]], index=["A-B"], columns=names)
    posterior = black_litterman(estimate.covariance, market=pd.Series(.25, names),
        risk_aversion=2.5, tau=.1, views=views, targets=pd.Series([.02], views.index),
        noise=pd.DataFrame([[.03**2]], views.index, views.index))
    inputs = dict(risky_gross=[.8, 1.3], safe_gross=1., wealth=100., income=[10.]*3,
                  income_risk=.6, correlation=-.5, liability=115., gamma=2., floor=5.)
    rows = []
    for n in (0, 101, 501, 2001):
        s = solve_income(**inputs) if not n else income_grid(**inputs, nodes=n)
        rows.append(dict(nodes=n, policy=s.weights[0][0], shortfall=s.mean_shortfall))
    sensitivity = []
    for floor in (5., 10.):
        for n in (501, 2001):
            r = income_grid(**dict(inputs, nodes=n, income=[2.]*24, risky_gross=[.9, 1.13],
                                   liability=160., floor=floor))
            sensitivity.append(dict(nodes=n, floor=floor, policy=r.weights[0][0],
                                    shortfall=r.mean_shortfall))
    summary = dict(visible=len(days)-1, common=common, shrinkage=intensity,
                   prior=posterior.equilibrium.to_dict(), posterior=posterior.excess_mean.to_dict())
    tables = dict(factor_covariance=estimate.covariance, shrinkage=cov, tree=pd.DataFrame(rows),
                  long_horizon=pd.DataFrame(sensitivity))
    if convex:
        dates = pd.date_range("2023-12-30", periods=3, freq=pd.DateOffset(years=1), tz="UTC")
        forecasts = pd.DataFrame([posterior.excess_mean+.02]*3, index=dates)
        for radius in (0, 1):
            p = funding_plan(forecasts, as_of=days[-1], available_at=days[-1],
                holdings=pd.Series(15., names), cash=40., liabilities=pd.Series([5., 5., 30.], dates),
                covariance=estimate.covariance, safe_return=.02, risk_aversion=2., fee_bps=20.,
                limits=pd.DataFrame(20., dates, names), max_weight=.45, turnover=.30,
                mean_covariance=posterior.mean_covariance, radius=radius)
            summary[f"risky_at_inception_{radius}"] = float(p.positions.iloc[0].sum())
            tables[f"balances_{radius}"] = p.balances
            tables[f"positions_{radius}"] = p.positions
    return summary, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/professional_portfolios")
    parser.add_argument("--convex", action="store_true")
    args = parser.parse_args()
    print(save_tables(args.output_dir, *study(convex=args.convex)) / "summary.json")
