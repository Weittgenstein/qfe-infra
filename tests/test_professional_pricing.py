from dataclasses import replace
from datetime import date
from math import exp, sqrt

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.special import ndtr

from examples.professional_pricing import coverage, market
from qfe_infra.derivatives import EuropeanOption, black_scholes, monte_carlo
from qfe_infra.derivatives.claims import arithmetic_average, delta_hedge, exercise_tree, geometric_average
from qfe_infra.derivatives.dated import Heston, present_value, quantlib_check
from qfe_infra.derivatives.smile import Mixture, fit_smile
from qfe_infra.stochastic import GBM


Q = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
CALL = EuropeanOption(kind="call", strike=100, maturity=1.)
PUT = replace(CALL, kind="put")


def test_rare_payoffs_are_flagged_and_shifted_intervals_recover():
    a = coverage(Q, repeats=1000, paths=1000)
    plain, shifted = list(a.loc[a.strike == 180].itertuples())
    assert (plain.raw, plain.raw_covered, plain.reported) == (916, 703, 0)
    assert shifted.rmse < plain.rmse / 10
    for r in a.loc[a.sampling == "importance"].itertuples():
        assert r.reported == 1000 and r.low < .95 < r.high


@pytest.mark.parametrize("option", [replace(CALL, strike=220), replace(PUT, strike=50)])
def test_tilt_preserves_target_on_both_tails(option):
    sample = monte_carlo(Q, option, paths=50000, seed=501, sampling="importance")
    assert sample.positive_payoffs / sample.paths == pytest.approx(.5, abs=.01)
    assert abs(sample.price - black_scholes(Q, option)) < 4*sample.standard_error
    with pytest.raises(ValueError):
        monte_carlo(Q, option, paths=50, seed=0, sampling="trial")


def test_early_exercise_bounds_limits_and_refinement():
    europe = exercise_tree(Q, CALL, steps=1000, american=False)
    assert europe == pytest.approx(black_scholes(Q, CALL), abs=.003)
    assert exercise_tree(Q, CALL, steps=1000) == pytest.approx(europe, abs=1e-12)
    p = exercise_tree(Q, PUT, steps=1000)
    assert p > black_scholes(Q, PUT)
    assert p == pytest.approx(exercise_tree(Q, PUT, steps=2000), abs=.001)
    assert exercise_tree(replace(Q, volatility=0.), replace(PUT, strike=120), steps=8) == 20.
    with pytest.raises(ValueError, match="probability"):
        exercise_tree(replace(Q, drift=.5), PUT, steps=1)


def test_irregular_geometric_fixings_and_arithmetic_variance_reduction():
    days = np.array([.1, .35, .62, .8, .98, 1.])
    times = np.r_[0., days]
    log_mean = np.log(100.) + .03 * days.mean()
    variance = .2**2 * np.minimum.outer(days, days).mean()
    z = (log_mean - np.log(100.)) / sqrt(variance)
    exact = exp(-.05) * (exp(log_mean + variance/2)*ndtr(z+sqrt(variance)) - 100*ndtr(z))
    assert geometric_average(Q, CALL, times=times) == pytest.approx(exact, abs=1e-12)
    raw, cv = [arithmetic_average(Q, CALL, times=times, paths=20000, seed=5, control=c)
               for c in (False, True)]
    assert cv.price >= exact
    assert cv.standard_error < raw.standard_error/10
    assert abs(raw.price - cv.price) < 5*raw.standard_error
    put = arithmetic_average(Q, PUT, times=times, paths=20000, seed=5)
    # The paired difference has an analytic risk-neutral expectation.
    parity = exp(-.05) * 100 * (np.mean(np.exp(.05 * days)) - 1)
    assert abs(cv.price - put.price - parity) < 5*(cv.standard_error + put.standard_error)
    assert arithmetic_average(Q, CALL, times=[0, 1], paths=4, seed=3).price == pytest.approx(
        black_scholes(Q, CALL))
    with pytest.raises(ValueError, match="fixing"):
        geometric_average(Q, CALL, times=[0., .8])


def test_short_call_is_self_financing_and_path_local():
    def hedge(end):
        return delta_hedge(Q, CALL, times=[0., .5, 1.], spots=[100., 94., end], fee_bps=12)

    path = hedge(110.)
    assert path[:-1] == hedge(88.)[:-1]
    assert path[-1].position == 0 and path[-1].settlement == 10.
    pv = black_scholes(Q, CALL)
    held = 0.
    for row in path:
        trade = (row.position-held)*row.spot
        pv -= exp(-.05*row.time)*(trade + .0012*abs(trade) + row.settlement)
        assert row.bank == pytest.approx(pv*exp(.05*row.time), abs=1e-12)
        held = row.position


def test_mixture_training_clock_and_identification():
    curve, quotes = market()
    train = [q for q in quotes if q.strike % 10 == 0]
    late = replace(train[0], available_at="2023-12-01T19:01:00Z", premium=1e6)
    fitted = fit_smile(curve, spot=100, quotes=[late, *train], vols=(.12, .25, .46))
    assert len(fitted.training) == len(train)
    assert fitted.model.weights == pytest.approx((.5, .35, .15), abs=1e-7)
    assert fitted.gradient_gap < 1e-7
    for q in quotes:
        price = fitted.model.price(expiry=q.expiry, kind=q.kind, strike=q.strike)
        assert abs(price-q.premium) < 1e-6
    with pytest.raises(ValueError, match="identify"):
        fit_smile(curve, spot=100, quotes=train[:2], vols=(.12, .25, .46))
    with pytest.raises(ValueError, match="probabilities"):
        replace(fitted.model, weights=(-.1, .4, .7))


def test_mixture_local_variance_from_normalized_call_derivatives():
    curve, _ = market()
    law = Mixture(curve=curve, spot=100., vols=(.11, .41), weights=(.65, .35))
    day = date(2024, 5, 1)
    t = curve.years(day)
    for level in (80., 100., 140.):
        k = level * curve.discount(day) / law.spot

        def normalized(h, x):
            return .65 * black_scholes(GBM(spot=1, drift=0, measure="Q", volatility=.11),
                                       replace(CALL, strike=x, maturity=h)) + .35 * black_scholes(
                GBM(spot=1, drift=0, measure="Q", volatility=.41),
                replace(CALL, strike=x, maturity=h))

        dt, dk = 1e-5, 1e-4
        derivative = (normalized(t+dt, k) - normalized(t-dt, k))/(2*dt)
        curvature = (normalized(t, k+dk) + normalized(t, k-dk) - 2*normalized(t, k))/dk**2
        assert derivative > 0 and curvature > 0
        assert law.local_volatility(day=day, level=level)**2 == pytest.approx(
            2*derivative/(k*k*curvature), rel=1e-5)


def test_dated_cash_flows_through_leap_day():
    curve, _ = market()
    d = date(2024, 2, 29)
    a, b = curve.dates[1:3]
    first = 1/(1-.02*31/365)
    second = (1-.012*31/365*first)/(1+.012*(b-a).days/365)
    weight = (d-a)/(b-a)
    expected = 2 * first**(1-weight) * second**weight * exp(-.01*90/365)
    assert present_value(curve, [(d, 2.)], spread=.01) == pytest.approx(expected, abs=1e-13)
    with pytest.raises(ValueError):
        present_value(curve, [(date(2026, 1, 1), -1.)])


def test_quantlib_rebootstrap_and_heston_parity_and_small_vol_of_variance():
    ql = pytest.importorskip("QuantLib")
    curve, _ = market()
    before = ql.Settings.instance().evaluationDate
    result = quantlib_check(curve, [(date(2024, 2, 29), 2.), (curve.dates[-1], 102.)])
    assert max(result[k] for k in ("discount_error", "forward_error", "pv_error")) < 1e-10
    h = Heston(initial=.04, mean=.04, reversion=2, vol_of_variance=.3, correlation=-.5)
    last = curve.dates[-1]
    terms = dict(spot=100., strike=100., expiry=last)
    c, p = (h.price(curve, kind=k, **terms) for k in ("call", "put"))
    assert c-p == pytest.approx(100.-100*curve.discount(last), abs=1e-10)
    flat = replace(h, vol_of_variance=.0001, correlation=0)
    bs = black_scholes(replace(Q, drift=curve.forward_rate(curve.dates[0], last)),
                       replace(CALL, maturity=curve.years(last)))
    assert flat.price(curve, kind="call", **terms) == pytest.approx(bs, abs=1e-6)
    assert before == ql.Settings.instance().evaluationDate


@pytest.mark.parametrize("func,args", [
    (exercise_tree, dict(steps=4)), (arithmetic_average, dict(times=[0, 1], paths=5, seed=0)),
    (geometric_average, dict(times=[0, 1])), (delta_hedge, dict(times=[0, 1], spots=[100, 110])),
])
def test_forecast_drift_cannot_enter_pricing(func, args):
    with pytest.raises(ValueError, match="Q dynamics"):
        func(replace(Q, measure="P"), CALL, **args)
