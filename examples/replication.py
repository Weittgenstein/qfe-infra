"""Recompute selected numerical results with separate formulas or independent implementations."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
from math import exp, pi, sqrt
import sys

import numpy as np
from scipy.integrate import quad

from qfe_infra.asset_pricing.french import read_french, replication
from qfe_infra.control import Market, Preferences, merton
from qfe_infra.derivatives import EuropeanOption, black_scholes
from qfe_infra.economics import reference
from qfe_infra.economics.distributional import hank_steady, nonlinear, sequence_jacobian
from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.economics.mixed_demand import estimate_demand, paired_markets
from qfe_infra.economics.structural_nk import NK, conditioning_error, fit_grid
from qfe_infra.stochastic import GBM


def saving():
    # Rebuild the discrete joint law by a dense probability update.
    solved = reference.solve("aiyagari")
    case = solved.solution[0]
    assets = np.array(solved.parameters["grids"][0]["assets"])
    rows = np.array(case["rows"])
    choices = np.abs(rows[:, 2, None]-assets).argmin(axis=1)
    transition = np.zeros((len(rows), len(rows)))
    for i, choice in enumerate(choices):
        transition[i, 2*choice:2*choice+2] = solved.parameters["transition"][i % 2]
    law = np.full(len(rows), 1/len(rows))
    for _ in range(20000):
        updated = law @ transition
        if np.max(abs(updated-law)) < 1e-14:
            break
        law = updated
    else:
        raise ArithmeticError("Distribution did not converge")
    np.testing.assert_allclose(law, rows[:, -1], rtol=0, atol=1e-8)
    np.testing.assert_allclose(case["k"], 7.4178, rtol=0, atol=.001)
    return dict(capital=case["k"], upper_mass=float(law[-2:].sum()),
                supply_gap=float(assets @ law.reshape(-1, 2).sum(axis=1)-case["k"]),
                mass_error=float(max(abs(law-rows[:, -1]))))


def macro():
    # Substitute pi = kappa*x/(1-beta*rho) in the IS equation for the policy innovation.
    model = NK()
    rho = model.persistence[2]
    slope = model.kappa/(1-model.beta*rho)
    x = -1/(model.sigma*(1-rho)+model.gap_response+(model.inflation_response-rho)*slope)
    expected = [x, slope*x, 1+(model.gap_response+model.inflation_response*slope)*x]
    sol = model.solve()
    np.testing.assert_allclose(sol.response[:, 2], expected, rtol=0, atol=1e-12)
    y = sol.simulate(periods=180, seed=81)
    alt = replace(model, scale=(.7, .7, .7))
    posterior = fit_grid(y, [model, alt], prior=[.1, .9])
    errors = conditioning_error(sol, y[:24])
    if max(errors.values()) > 1e-10 or posterior.probabilities[0] < .999:
        raise ArithmeticError("Failed Gaussian control")
    ss = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
    news = 1e-4*.5**np.arange(12)
    linear = sequence_jacobian(ss, len(news)).response(news)
    symmetric = (nonlinear(ss, news).output-nonlinear(ss, -news).output)/2
    np.testing.assert_allclose(linear, symmetric, rtol=0, atol=1e-8)
    return dict(nk_unit_policy=expected, dense=errors, posterior_mass=float(posterior.probabilities[0]),
                hank_impact=float(linear[0]), path_error=float(max(abs(linear-symmetric))))


def claims():
    market = Market(.02, (.08,), ((.04,),))
    sol = merton(market, Preferences(2.5, .03, 1.), wealth=100., remaining=5.)
    # Maximize the local certainty-equivalent growth rate by direct enumeration.
    w = np.linspace(-1., 2., 30001)
    rate = .02+.06*w-.5*2.5*.04*w**2
    np.testing.assert_allclose(sol.weights, [w[rate.argmax()]], rtol=0, atol=1e-12)
    call = EuropeanOption(kind="call", strike=100, maturity=1.)
    price = black_scholes(GBM(spot=100, volatility=.2, measure="Q", drift=.05), call)
    def integrand(z):
        return exp(-.05-z*z/2)*100*(exp(.03+.2*z)-1)/sqrt(2*pi)
    direct, error = quad(integrand, -.15, 12., epsabs=1e-12, epsrel=1e-12)
    np.testing.assert_allclose(price, direct, rtol=0, atol=1e-10)
    return dict(weight=float(sol.weights[0]), call=price, quadrature_error=error, difference=abs(price-direct))


def industrial():
    data = paired_markets()
    with redirect_stdout(sys.stderr):
        fit, panel, _ = estimate_demand(data.drop(columns=["truth_quality", "truth_cost"]),
            instruments=("cost_shift", "peer_shift", "other_shift"),
            exclusion="Opposite unobserved qualities in each pair at identical costs.")
    np.testing.assert_allclose([fit["sensitivity"], fit["dispersion"]], [1.25, .65], rtol=0, atol=1e-7)
    np.testing.assert_allclose(panel.cost, data.truth_cost, rtol=0, atol=1e-7)
    return dict(sensitivity=fit["sensitivity"], dispersion=fit["dispersion"],
                cost_error=float(max(abs(panel.cost-data.truth_cost))))


def factors(root):
    sample = read_french(root)
    audit, _ = replication(sample)
    # Calendar averages of the two individual return spreads, in decimal units.
    small, _, value, large, _, big_value = sample.legs.to_numpy().T
    spreads = ((value-small)+(big_value-large))/2
    np.testing.assert_allclose(spreads, sample.official.HML, rtol=0, atol=5.1e-5)
    return dict(months=audit["months"], errors=audit["factor_max_abs_error"],
                full_years=audit["annual"]["periods"], annual_misses=audit["annual"]["outside_rounding"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia", action="store_true")
    parser.add_argument("--pyblp", action="store_true")
    parser.add_argument("--french")
    args = parser.parse_args()
    report = dict(macro=macro(), claims=claims())
    if args.julia:
        report["saving"] = saving()
    if args.pyblp:
        report["industrial"] = industrial()
    if args.french:
        report["factors"] = factors(args.french)
    print(json.dumps(report, allow_nan=False, indent=2))
