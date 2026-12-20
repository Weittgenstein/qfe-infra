from dataclasses import replace

import pytest

from examples.option_surface import inputs
from qfe_infra.derivatives import EuropeanOption, black_scholes, calibrate_surface, greeks
from qfe_infra.stochastic import GBM


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("rate", [-.025, .07])
def test_greeks_by_central_revaluation(kind, rate):
    m = GBM(spot=104., volatility=.28, measure="Q", drift=rate)
    o = EuropeanOption(kind=kind, strike=97, maturity=1.3)
    g = greeks(m, o)
    price = black_scholes(m, o)
    for field, name, h in [("spot", "delta", .01), ("volatility", "vega", .00001),
                           ("drift", "rho", .00001)]:
        up, down = [black_scholes(replace(m, **{field: getattr(m, field)+x}), o) for x in (h, -h)]
        assert (up-down)/(2*h) == pytest.approx(getattr(g, name), rel=1e-7)
        if field == "spot":
            assert (up+down-2*price)/h**2 == pytest.approx(g.gamma, rel=1e-6)
    short, long = [black_scholes(m, replace(o, maturity=o.maturity+x)) for x in (-1e-5, 1e-5)]
    assert (short-long)/2e-5 == pytest.approx(g.theta, rel=1e-7)
    assert g.theta + .5*m.volatility**2*m.spot**2*g.gamma + rate*(m.spot*g.delta-price) == pytest.approx(0)
    for bad in [replace(m, volatility=0), replace(m, measure="P")]:
        with pytest.raises(ValueError):
            greeks(bad, o)
    with pytest.raises(ValueError):
        greeks(m, replace(o, maturity=0))


def test_calibration_holdout_and_revisions():
    args = inputs()
    result = calibrate_surface(**args)
    assert len(result.rows) == 20 and sum(r.held_out for r in result.rows) == 4
    assert result.train_rmse < 1e-10 and result.holdout_rmse < 1e-10
    expected = [.22]*10 + [.24]*10
    assert [r.fitted_vol for r in result.rows] == pytest.approx(expected, abs=1e-10)
    assert [r.implied_vol for r in result.rows] == pytest.approx(expected, abs=1e-10)
    t = "2024-03-11T21:10Z"
    later = [replace(q, revision="late", premium=q.premium+.01, published_at="2024-03-11T21:05Z",
                     available_at=t) for q in args["quotes"] if q.strike == 105]
    args["quotes"] = later + args["quotes"][::-1]
    assert calibrate_surface(**args) == result
    args["curve"] = replace(args["curve"], as_of=t)
    changed = calibrate_surface(**args)
    assert changed.holdout_rmse == pytest.approx(.01)
    assert [r.fitted_vol for r in changed.rows] == [r.fitted_vol for r in result.rows]
    assert changed.train_rmse == result.train_rmse


def test_training_smile_is_not_fit_exactly():
    args = inputs()
    args["quotes"] = [replace(q, premium=q.premium+.04) if q.strike == 100 else q for q in args["quotes"]]
    fit = calibrate_surface(**args)
    assert fit.train_rmse > 0 and fit.holdout_rmse > 0
    for expiry, _ in args["held_out"]:
        score = sum(r.error*r.sensitivities.vega for r in fit.rows if not r.held_out and r.quote.expiry == expiry)
        assert score == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("problem", ["bounds", "parity", "Vertical", "Butterfly", "Calendar", "Ambiguous"])
def test_inconsistent_chain(problem):
    args = inputs()
    chain = args["quotes"]
    if problem == "bounds":
        chain[0] = replace(chain[0], premium=1.)
    if problem == "parity":
        chain[1] = replace(chain[1], premium=chain[1].premium+.02)
    if problem in ("Vertical", "Butterfly"):
        for i in [4, 5]:
            chain[i] = replace(chain[i], premium=chain[i].premium+(5 if problem == "Vertical" else 1))
    if problem == "Calendar":
        # A valid late slice in isolation with much less total variance.
        for i in range(10, 20):
            q = chain[i]
            opt = EuropeanOption(kind=q.kind, strike=q.strike, maturity=1)
            m = GBM(spot=100, drift=.04, measure="Q", volatility=.10)
            chain[i] = replace(q, premium=black_scholes(m, opt))
    if problem == "Ambiguous":
        chain.append(chain[0])
    with pytest.raises(ValueError, match=problem):
        calibrate_surface(**args)


def test_bad_split_or_input():
    args = inputs()
    q = args["quotes"][0]
    for held in ([], [q.key[:2] for q in args["quotes"]], [(q.expiry, 500)]):
        with pytest.raises(ValueError):
            calibrate_surface(**dict(args, held_out=held))
    for bad in [dict(premium=float("nan")), dict(kind="american"), dict(strike=0),
                dict(expiry=q.observed_at.date())]:
        with pytest.raises(ValueError):
            replace(q, **bad)
