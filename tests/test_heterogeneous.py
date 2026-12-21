"""Independent probability, intertemporal and market checks for CE22."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from qfe_infra.economics.heterogeneous import (Income, Savings, aiyagari, huggett,
                                                rouwenhorst, stationary)


def test_persistent_and_iid_log_moments():
    process = rouwenhorst(6, -.57, .42, transitory_sd=.15)
    p, w = process.transition, process.weights
    z = np.log(process.efficiency)
    z -= w @ z
    assert w @ z**2 == pytest.approx(.42**2 + .15**2)
    assert (z*w) @ p @ z == pytest.approx(-.57*.42**2)
    assert (z*w) @ p @ p @ z == pytest.approx(.57**2*.42**2)
    np.testing.assert_allclose(w, np.repeat([1, 5, 10, 10, 5, 1], 2)/64)


def test_propagation_and_euler_inequality_checked_by_enumeration():
    labor = Income([.5, 1., 1.5], [[.8, .15, .05], [.1, .8, .1], [.05, .15, .8]])
    pref = Savings(points=81, floor=-1, ceiling=30)
    ss = stationary(labor, pref, rate=.02)
    a = pref.grid
    np.testing.assert_allclose(ss.mass, ss.advance(ss.mass), atol=1e-12)
    np.testing.assert_allclose(ss.saving+ss.consumption,
                               1.02*a[:, None]+labor.efficiency, atol=1e-13)
    for i, j in np.ndindex(ss.saving.shape):
        choice = ss.saving[i, j]
        rhs = pref.beta*1.02*sum(p/np.interp(choice, a, ss.consumption[:, k])**2
                                  for k, p in enumerate(labor.transition[j]))
        residual = 1-ss.consumption[i, j]**2*rhs
        assert residual >= -.002
        if choice > pref.floor:
            assert abs(residual) < .002
    m = np.zeros_like(ss.mass)
    m[33, 0], m[0, 2] = .3, .7
    predicted = ss.advance(m)
    assert a @ predicted.sum(axis=1) == pytest.approx(np.sum(m*ss.saving))
    np.testing.assert_allclose(predicted.sum(axis=0), m.sum(axis=0) @ labor.transition)
    with pytest.raises(ValueError):
        ss.advance(m*2)


def test_capital_supply_and_bond_clearing():
    labor = rouwenhorst(3, transitory_sd=0)
    small = aiyagari(labor, Savings(points=81))
    large = aiyagari(labor, Savings(points=161))
    assert large.diagnostics["euler_mean"] < small.diagnostics["euler_mean"]
    assert abs(large.rate-small.rate) < .0003
    assert abs(large.quantile(.9)-small.quantile(.9)) < 1.
    assert large.wage == pytest.approx(.67*large.assets**.33)
    assert large.rate == pytest.approx(.33*large.assets**(-.67)-.06)
    assert np.sum(large.mass*large.consumption) == pytest.approx(large.assets**.33-.06*large.assets)
    bond = huggett(labor, Savings(points=81, floor=-1.))
    assert abs(bond.assets) < 1e-8
    assert bond.saving.min() == -1.
    assert np.sum(bond.mass*bond.consumption) == pytest.approx(1.)


def test_deterministic_endowment_and_nonconvergence():
    s = stationary(Income([1], [[1]]), Savings(points=20), rate=0.)
    assert s.assets == pytest.approx(0, abs=1e-12)
    assert s.consumption[0, 0] == 1
    with pytest.raises(ArithmeticError, match="converge"):
        stationary(rouwenhorst(), max_iter=1)


@pytest.mark.parametrize("bad", [
    lambda: rouwenhorst(True), lambda: rouwenhorst(2, 1), lambda: rouwenhorst(2, 0, -.01),
    lambda: Income([.8, 1.2], np.eye(2)), lambda: Income([1], [[.99]]),
    lambda: Income([2], [[1]]), lambda: Savings(points=2), lambda: Savings(beta=np.nan),
    lambda: huggett(rouwenhorst(), Savings()), lambda: stationary(rouwenhorst(), rate=.2),
    lambda: stationary(rouwenhorst(), Savings(floor=-100.), rate=.01),
    lambda: aiyagari(rouwenhorst(), Savings(points=65), bracket=(.02, 0.)),
])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        bad()
