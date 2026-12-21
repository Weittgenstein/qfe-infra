import numpy as np
import pandas as pd
import pytest

from qfe_infra.control.income import solve_income
from qfe_infra.control.income_grid import income_grid
from qfe_infra.risk.funding import funding_plan
from qfe_infra.risk.posterior import black_litterman, factor_risk, shrink_covariance


def panel():
    rng = np.random.default_rng(983)
    index = pd.date_range("2021", periods=80, tz="UTC")
    f = pd.DataFrame(rng.normal(size=(80, 2)), index, ["x", "y"])
    y = pd.DataFrame({"a": 1.2*f.x - .75*f.y + 4, "b": f.y - 1.}, index)
    y.loc[index[:25], "a"] = np.nan
    return y, f, dict(known=index.to_series()+pd.Timedelta(days=1), as_of=index[-1])


def test_unbalanced_pairs_and_late_observations():
    y, f, timing = panel()
    r = factor_risk(y, f, periods=1, **timing)
    b = np.array([[1.2, -.75], [0., 1.]])
    np.testing.assert_allclose(r.exposures, b, atol=1e-12)
    np.testing.assert_allclose(r.covariance, b @ f.iloc[:-1].cov().to_numpy() @ b.T, atol=1e-12)
    assert r.observations.to_list() == [54, 79]
    y.iloc[-1] = np.inf
    f.iloc[-1] = np.nan
    assert r.covariance.equals(factor_risk(y, f, periods=1, **timing).covariance)
    with pytest.raises(ValueError, match="Rank"):
        factor_risk(y, f.assign(z=f.x), **timing)
    with pytest.raises(ValueError, match="availability"):
        factor_risk(y, f, **dict(timing, known=timing["known"]-pd.Timedelta(days=2)))


def test_shrinkage_target_and_clock():
    pytest.importorskip("sklearn")
    y, _, timing = panel()
    cov, weight, n = shrink_covariance(y, periods=1, **timing)
    raw = y.iloc[:-1].dropna().cov(ddof=0)
    assert n == 54 and 0 < weight <= 1
    expected = (1-weight)*raw + weight*np.eye(2)*np.trace(raw)/2
    np.testing.assert_allclose(cov, expected, atol=1e-11)
    with pytest.raises(ValueError, match="common"):
        shrink_covariance(y, minimum=55, **timing)


def test_correlated_views_against_precision_form():
    names, labels = list("abc"), list("xy")
    sigma = pd.DataFrame(np.diag([.03, .05, .07]), index=names, columns=names)
    w = pd.Series([.1, .4, .5], index=names)
    p = pd.DataFrame([[1., -1., 0.], [0., .5, .5]], labels, names)
    omega = pd.DataFrame([[.05, .01], [.01, .03]], labels, labels)
    q = pd.Series([.12, .03], index=labels)
    options = dict(market=w, tau=.2, views=p, targets=q, noise=omega, risk_aversion=2.)
    posterior = black_litterman(sigma, **options)
    precision, error = np.linalg.inv(.2*sigma), np.linalg.inv(omega)
    a = p.to_numpy()
    m = np.linalg.inv(precision + a.T @ error @ a)
    expected = m @ (precision @ (2*sigma @ w).to_numpy() + a.T @ error @ q.to_numpy())
    np.testing.assert_allclose(posterior.excess_mean, expected)
    np.testing.assert_allclose(posterior.mean_covariance, m)
    np.testing.assert_allclose(posterior.predictive_covariance, m + sigma)
    for bad in (dict(views=p.iloc[::-1]), dict(noise=omega*0.), dict(tau=0.)):
        with pytest.raises(ValueError):
            black_litterman(sigma, **{**options, **bad})


def plan_data(n=1, periods=1):
    dates = pd.date_range("2024", periods=periods, tz="UTC")
    names = list("ABC")[:n]
    cov = pd.DataFrame(np.diag([.01, .02, .03][:n]), names, names)
    t = "2023-12-31T12:00Z"
    return dict(forecasts=pd.DataFrame(.12, dates, names), holdings=pd.Series(0., names),
                as_of=t, available_at=t, liabilities=pd.Series(0., dates), covariance=cov,
                cash=100., fee_bps=0., risk_aversion=2., safe_return=0.,
                limits=pd.DataFrame(100., dates, names))


def test_agreement_with_existing_optimizer_and_closed_form():
    pytest.importorskip("cvxpy")
    from qfe_infra.risk.optimizer import optimize

    settings = plan_data(n=3)
    result = funding_plan(**settings)
    exact = np.array([6, 3, 2])/11
    np.testing.assert_allclose(result.positions.iloc[0]/100, exact, atol=1e-6)
    np.testing.assert_allclose(optimize(settings["covariance"]), exact, atol=1e-5)


def test_ellipsoid_support_and_fees_against_single_asset_optimum():
    pytest.importorskip("cvxpy")
    params = plan_data()
    params.update(forecasts=params["forecasts"]*.25, fee_bps=50,
                  mean_covariance=.01*params["covariance"], radius=2.)
    p = funding_plan(**params)
    optimum = 100*(.03-.005-2*.01)/(.01*2)
    assert p.positions.iat[0, 0] == pytest.approx(optimum, abs=1e-5)
    assert p.balances.ambiguity.iloc[0] == pytest.approx(.02*optimum)
    params["limits"].iloc[0, 0] = 20.
    assert funding_plan(**params).positions.iat[0, 0] == pytest.approx(20., abs=1e-5)


def test_path_funding_and_liquidity_by_direct_reconstruction():
    pytest.importorskip("cvxpy")
    args = plan_data(n=2, periods=3)
    args["liabilities"].iloc[:] = [13., 6., 43.]
    args.update(cash=60., holdings=pd.Series([0., 40.], index=list("AB")), safe_return=.02,
                fee_bps=50., turnover=.32, max_weight=.6)
    plan = funding_plan(**args)
    position, bank = args["holdings"], 60.
    for day, orders in plan.trades.iterrows():
        position = position + orders
        fee = .005 * orders.abs().sum()
        assert orders.clip(lower=0.).sum() <= 32+1e-6
        assert -orders.clip(upper=0.).sum() <= 32+1e-6
        bank -= orders.sum() + fee
        assert position.max() <= .6*(bank+position.sum()) + 1e-6
        bank = bank*1.02 - args["liabilities"][day]
        assert bank > -1e-6
        position *= 1 + args["forecasts"].loc[day]
        assert bank + position.sum() == pytest.approx(plan.balances.closing[day], abs=1e-8)
    with pytest.raises(ValueError, match="infeasible"):
        funding_plan(**dict(args, liabilities=args["liabilities"]*10))
    with pytest.raises(ValueError, match="decision"):
        funding_plan(**dict(args, available_at="2024-01-01T00:00Z"))
    with pytest.raises(ValueError, match="ordered"):
        funding_plan(**dict(args, forecasts=args["forecasts"].iloc[::-1]))


def test_grid_converges_to_full_tree_with_borrowing_floor():
    pytest.importorskip("scipy")
    args = dict(risky_gross=[.8, 1.3], safe_gross=1., wealth=100., income=[10.]*3,
                income_risk=.6, correlation=-.5, liability=115., gamma=2., floor=5.)
    exact = solve_income(**args)
    rough, fine = (income_grid(**args, nodes=n) for n in (101, 2001))
    assert fine.weights[0][0] == pytest.approx(exact.weights[0][0], abs=.0003)
    assert fine.mean_shortfall == pytest.approx(exact.mean_shortfall, abs=.0003)
    assert abs(fine.mean_shortfall - exact.mean_shortfall) < abs(rough.mean_shortfall - exact.mean_shortfall)
    assert fine.terminal_probabilities.sum() == pytest.approx(1.)
    assert (fine.terminal_probabilities >= 0).all()
    assert fine.expected_utility > rough.expected_utility


def test_twenty_year_cash_only_policy_and_bad_inputs():
    args = dict(risky_gross=[.8, 1.3], safe_gross=1., wealth=100., income=[1.]*20,
                income_risk=0., correlation=1., liability=130., gamma=2., floor=5., max_weight=0.)
    s = income_grid(**args)
    assert s.mean_shortfall == pytest.approx(10.)
    assert all((p == 0).all() for p in s.weights)
    for bad in (dict(nodes=True), dict(correlation=-2.), dict(income=[])):
        with pytest.raises(ValueError):
            income_grid(**{**args, **bad})
