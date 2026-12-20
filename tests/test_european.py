from dataclasses import replace
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from qfe_infra.derivatives import EuropeanOption, black_scholes, monte_carlo
from qfe_infra.stochastic import GBM


Q = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
CALL = EuropeanOption(kind="call", strike=100, maturity=1)
PUT = replace(CALL, kind="put")


@pytest.mark.parametrize("option,expected", [(CALL, 10.450583572185565), (PUT, 5.573526022256971)])
def test_analytic_benchmark_and_discounted_samples(option, expected):
    assert black_scholes(Q, option) == pytest.approx(expected, abs=1e-12)
    sample = monte_carlo(Q, option, paths=100000, seed=1604)
    assert sample == monte_carlo(Q, option, paths=100000, seed=1604)
    assert abs(sample.price - expected) < 5 * sample.standard_error
    # Independent exponential transform of normals using the same random stream.
    z = np.random.Generator(np.random.PCG64(1604)).standard_normal(100000)
    signed = (100 * np.exp(.03 + .2 * z) - 100) * (1 if option.kind == "call" else -1)
    raw = signed.clip(min=0) * exp(-.05)
    assert sample.price == pytest.approx(raw.mean(), abs=1e-13)
    assert sample.standard_error == pytest.approx(raw.std(ddof=1) / sqrt(len(raw)), abs=1e-14)
    lo, hi = sample.interval_95
    assert hi - lo == pytest.approx(3.91992796908 * sample.standard_error)
    assert sample.positive_payoffs == np.count_nonzero(raw)


@pytest.mark.parametrize("rate,vol,time,strike", [(-.04,.3,2,90), (.02,.6,.1,120), (0,.12,5,80),
                                                 (.03,.8,1,300), (.01,.2,.0001,100)])
def test_prices_match_split_normal_quadrature_and_parity(rate, vol, time, strike):
    q = replace(Q, drift=rate, volatility=vol)
    pv = strike * exp(-rate*time)
    threshold = (log(strike / q.spot) - (rate - vol**2/2)*time) / (vol*sqrt(time))

    def integrand(z):
        s = q.spot * exp((rate - vol**2/2)*time + vol*sqrt(time)*z)
        return (s - strike) * exp(-rate*time - z*z/2) / sqrt(2*pi)

    c, p = [black_scholes(q, replace(o, strike=strike, maturity=time)) for o in (CALL, PUT)]
    assert c == pytest.approx(quad(integrand, threshold, 12, epsabs=1e-12)[0], abs=1e-10)
    assert p == pytest.approx(-quad(integrand, -12, threshold, epsabs=1e-12)[0], abs=1e-10)
    assert c-p == pytest.approx(q.spot-pv, abs=1e-12)
    assert max(0, q.spot-pv) <= c <= q.spot
    assert max(0, pv-q.spot) <= p <= pv


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("time,vol", [(0, .2), (1, 0), (0, 0)])
def test_deterministic_prices(kind, time, vol):
    q = replace(Q, drift=-.03, volatility=vol)
    opt = EuropeanOption(kind=kind, strike=95, maturity=time)
    expected = max((1 if kind == "call" else -1) * (100 - 95*exp(.03*time)), 0)
    assert black_scholes(q, opt) == expected
    result = monte_carlo(q, opt, paths=10, seed=1)
    assert result.price == expected and result.interval_95 == (expected, expected)
    assert result.standard_error == 0


def test_rare_payoff_without_hits_does_not_claim_zero_uncertainty():
    option = replace(CALL, strike=500)
    estimate = monte_carlo(Q, option, paths=100, seed=1)
    assert black_scholes(Q, option) > 0
    assert estimate.price == estimate.positive_payoffs == 0
    assert estimate.interval_95 is estimate.standard_error is None


@pytest.mark.parametrize("option", [CALL, replace(CALL, maturity=0)])
def test_pricing_rejects_physical_forecast(option):
    p = replace(Q, measure="P")
    with pytest.raises(ValueError, match="Q"):
        black_scholes(p, option)
    with pytest.raises(ValueError, match="Q"):
        monte_carlo(p, option, paths=10, seed=1)


@pytest.mark.parametrize("bad", [dict(kind="american"), dict(strike=0), dict(maturity=-.01),
                                 dict(strike=np.inf), dict(maturity=True)])
def test_invalid_contract(bad):
    with pytest.raises(ValueError):
        replace(CALL, **bad)


@pytest.mark.parametrize("paths,seed", [(1, 0), (1.1, 1), (2, -1), (2, False)])
def test_invalid_sampling_even_when_deterministic(paths, seed):
    with pytest.raises(ValueError):
        monte_carlo(Q, replace(PUT, maturity=0), paths=paths, seed=seed)
