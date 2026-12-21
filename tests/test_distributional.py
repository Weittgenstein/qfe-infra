"""Check fiscal solvency, market clearing and the differentiated model separately."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("scipy")
from qfe_infra.economics.distributional import Rules, hank_steady, nonlinear, sequence_jacobian
from qfe_infra.economics.heterogeneous import Savings, rouwenhorst


@pytest.fixture(scope="module")
def ss():
    return hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))


def test_locked_balance_and_local_cash_mpc(ss):
    r = ss.rules
    z, h = ss.efficiency, ss.pension_grid
    np.testing.assert_allclose(ss.transition @ h, (1-r.payout)*h + r.payout*r.pension*z)
    assert (ss.mass*h).sum() == pytest.approx(r.pension)
    assert (ss.mass*ss.saving).sum() == pytest.approx(r.debt)
    assert (ss.mass*ss.consumption).sum() == pytest.approx(1-r.spending)
    assert 0 < ss.mpc.min() < ss.mpc.max() == 1
    assert ss.diagnostics["euler_mean"] < 1e-4
    assert ss.diagnostics["stationary_l1"] < 1e-10
    # Recover a local policy slope by changing cash at fixed future prices.
    a = ss.preferences.grid
    for i, j in [(0, 0), (18, 1), (60, 5)]:
        future = ss.consumption**(-ss.preferences.gamma) @ ss.transition[j]
        x = a + (ss.preferences.beta*(1+r.rate)*future)**(-1/ss.preferences.gamma)
        cash = ss.saving[i, j]+ss.consumption[i, j]
        up, down = np.interp([cash+1e-6, cash-1e-6], x, a)
        assert ss.mpc[i, j] == pytest.approx(1-(up-down)/2e-6, abs=2e-8)


def test_nonlinear_prices_balance_sheets_and_resource_account(ss):
    m = .0005*.65**np.arange(8)
    g = np.eye(8)[4]*.0003
    p = nonlinear(ss, m, purchases=g)
    r, z, h = ss.rules, ss.efficiency, ss.pension_grid
    rates = p.gross_real
    np.testing.assert_allclose(np.log(p.nominal/(1+r.rate)),
                               r.phi_pi*p.inflation+r.phi_y*np.log(p.output)+m)
    np.testing.assert_allclose(p.inflation, r.price_discount*np.r_[p.inflation[1:], 0.]
                               + r.slope*np.log(p.output), atol=1e-12)
    np.testing.assert_allclose(rates*np.exp(np.r_[p.inflation, 0.]), np.r_[1+r.rate, p.nominal])
    np.testing.assert_allclose(p.tax+r.debt, r.debt*rates[:-1]+p.spending+r.rate*r.pension)
    np.testing.assert_allclose(p.mass.sum(axis=1) @ h, r.pension, atol=1e-9)
    np.testing.assert_allclose(p.mass.sum(axis=2) @ ss.preferences.grid, r.debt, atol=1e-9)
    for t in range(8):
        income = (p.output[t]-p.tax[t]-r.payout*r.pension)*z + (r.payout+r.rate)*h
        balances = income + ss.preferences.grid[:, None]*rates[t] - p.saving[t]
        assert balances.min() > 0
        assert (balances*p.mass[t]).sum() == pytest.approx(p.consumption[t], abs=1e-10)
    np.testing.assert_allclose(p.consumption+p.spending, p.output, atol=1e-9, rtol=0)
    assert p.diagnostics["terminal_l1"] > 0


def test_tangent_equilibrium_matches_anticipated_and_current_shocks(ss):
    jac = sequence_jacobian(ss, 6)
    eps = 1e-5
    assert jac.residual < 1e-10
    assert jac.monetary[0, 2] < 0
    for m, g in [(np.eye(6)[0], np.zeros(6)), (np.zeros(6), np.eye(6)[4]),
                 (.65**np.arange(6), np.eye(6)[5])]:
        plus = nonlinear(ss, eps*m, purchases=eps*g)
        minus = nonlinear(ss, -eps*m, purchases=-eps*g)
        dy = (plus.output-minus.output)/(2*eps)
        dc = (plus.consumption-minus.consumption)/(2*eps)
        expected = jac.response(m, purchases=g)
        np.testing.assert_allclose(dy, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(dc, expected-g, atol=1e-6, rtol=0)
    assert nonlinear(ss, .01*.5**np.arange(6)).diagnostics["switched_mass"] > 0


def test_steady_moments_cannot_identify_policy_slope(ss):
    alternative = replace(ss, rules=replace(ss.rules, slope=.10))
    for state in [ss, alternative]:
        np.testing.assert_allclose(nonlinear(state, np.zeros(4)).output, 1, atol=1e-9, rtol=0)
    assert not np.allclose(sequence_jacobian(ss, 4).monetary, sequence_jacobian(alternative, 4).monetary)


def test_single_asset_limit_and_invalid_paths():
    labor = rouwenhorst(3, .8, .35)
    ss = hank_steady(labor, Rules(pension=0), preferences=Savings(points=51, ceiling=40))
    assert ss.pension_grid.max() == 0
    assert ss.diagnostics["clearing"]["resources"] == pytest.approx(0., abs=1e-9)
    with pytest.raises(ValueError):
        hank_steady(labor, Rules(debt=60))
    with pytest.raises(ValueError):
        nonlinear(ss, [.01], purchases=[-1])
    with pytest.raises(ValueError):
        nonlinear(ss, [np.nan])
    with pytest.raises(ValueError):
        sequence_jacobian(ss, 0)
    with pytest.raises(ValueError):
        sequence_jacobian(ss, 3).response([.01])
    with pytest.raises(ValueError):
        Rules(phi_pi=.8)


def test_negative_net_rates_keep_gross_returns_and_fund_payout_positive():
    with pytest.raises(ValueError):
        Rules(rate=-.04, payout=.04)
    ss = hank_steady(rouwenhorst(3, .97, .8, transitory_sd=0.), Rules(rate=-.0025))
    assert ss.preferences.beta < 1
    assert abs(ss.diagnostics["clearing"]["resources"]) < 1e-8
    assert np.all(nonlinear(ss, [.001, .0005]).gross_real > 0)
