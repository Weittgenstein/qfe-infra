import numpy as np
import pytest

from qfe_infra.learning import continuous as c


def test_value_martingale_and_falsification():
    report, tables = c.continuous_study()
    assert not report["failures"] and len(report["seed_dispersion"]) == 4
    moments = tables["moments"]
    for name in ("constant", "lagged_log_wealth"):
        oracle = moments.loc[128, "merton", name]
        wrong = moments.loc[128, "wrong_value", name]
        assert abs(oracle["mean"]) < 3*oracle.se
        assert abs(wrong["mean"]) > 6*wrong.se
    metrics = tables["metrics"]
    exact = metrics.loc[128, "merton"]
    assert exact.weight == pytest.approx(.75)
    for label in ["hjb", *map(str, c.SEEDS)]:
        errors = metrics.xs(label, level="solver")
        assert (np.diff(errors.max_rate_error) < 0).all()
        assert errors.max_relative_value_error.iloc[-1] < .001
        assert errors.max_weight_error.iloc[-1] < .01
        assert abs(errors.wealth_equivalent_ratio.iloc[-1]-1) < .0001


def test_one_step_bellman_update_and_training_only():
    w, m, v = c.fit(16, c.SEEDS[0])
    dt = c.HORIZON/16
    z = np.random.default_rng(c.SEEDS[0]).normal(size=c.PAIRS)
    innovations = np.r_[z, -z]*np.sqrt(dt)

    def score(pi, rate):
        log_return = (.02+.06*pi-.02*pi**2-rate)*dt+.2*pi*innovations
        return ((1-np.exp(-.04*dt))*(-1/rate)/.04
                + np.exp(-.04*dt)*v[1]*np.mean(np.exp(-log_return)))

    assert score(w[0], m[0]) == pytest.approx(v[0], abs=1e-12)
    for direction in (-1, 1):
        assert score(w[0]+direction*.01, m[0]) < v[0]
        assert score(w[0], m[0]+direction*.01) < v[0]
    _, t = c.continuous_study(test_seed=999)
    actual = t["policies"].xs((16, str(c.SEEDS[0])), level=["steps", "solver"]).consumption_rate
    np.testing.assert_array_equal(m, actual)


def test_reject_infeasible_controls_and_terminal_error():
    w, m, v = c.fit(16, 21)
    z = np.zeros((10, 16))
    with pytest.raises(ValueError):
        c.rollout(w, -m, z)
    v[-1] += .1
    with pytest.raises(ArithmeticError):
        list(c.martingale(w, m, v, z))
