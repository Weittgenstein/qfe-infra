"""Independent controls on synthetic inputs. Run with the econometrics extra."""
import argparse
from dataclasses import asdict, replace
from datetime import date
import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from qfe_infra.corporate.accounting import benchmark
from qfe_infra.corporate.operations import Plan, Position, advance
from qfe_infra.corporate.valuation import dcf
from qfe_infra.derivatives import EuropeanOption, black_scholes, greeks
from qfe_infra.economics.distributional import hank_steady, nonlinear, sequence_jacobian
from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.investment import Account, Intent, audit
from qfe_infra.risk.optimizer import Limits, optimize
from qfe_infra.stochastic import GBM
from qfe_infra.verification import (
    check_ewma, compare, european_reference, iv_two_way_reference, minimum_variance_gap,
)


def variance():
    from qfe_infra.econometrics import volatility

    returns = pd.Series([.01, -.02, .015, .04, .002, .2], index=pd.bdate_range("2020-03-02", periods=6))
    cutoff = returns.index[-2]
    fit = volatility(returns, model="ewma", as_of=cutoff, decay=.9, steps=3)
    return check_ewma(returns, fit, as_of=cutoff, decay=.9, steps=3)


def panel():
    from qfe_infra.econometrics import iv_2sls

    # Two observations per firm-quarter ensure the intersection term must
    # itself be clustered. Use explicit fixed effects in both stages.
    rng = np.random.default_rng(56)
    n = 12 * 10 * 2
    ids = pd.DataFrame(dict(firm=np.repeat(np.arange(12), 20),
                            quarter=np.tile(np.repeat(np.arange(10), 2), 12)))
    controls = pd.get_dummies(ids.astype(str), drop_first=True, dtype=float)
    shocks = rng.normal(size=(n, 4))
    z = pd.DataFrame(shocks[:, :2], columns=["cost", "freight"])
    price = pd.DataFrame(dict(price=z.cost + .5*z.freight + shocks[:, 2]))
    sales = .2*ids.firm - .3*ids.quarter - 1.5*price.price + shocks[:, 2] + shocks[:, 3]
    fit = iv_2sls(sales, price, z, controls=controls, cov="cluster", clusters=ids).regression
    shared = controls.copy()
    shared.insert(0, "const", 1.)
    beta, sandwich = iv_two_way_reference(sales, shared.join(price), shared.join(z), ids)
    evidence = dict(method="Projected QR and cluster influence sums", tolerance=1e-10,
                    shared="Same observations, effects, CR1 convention and BLAS",
                    limitation="No exclusion test or few-cluster coverage guarantee")
    return (compare("2SLS", fit.params, beta, unit="model coefficient", **evidence),
            compare("Two-way covariance", fit.covariance, sandwich,
                    unit="pairwise coefficient products", **evidence))


def options():
    s, v, r, t, q = 100., .25, .04, .75, .02
    reference = european_reference(kind="put", spot=s, strike=110, maturity=t,
                                   rate=r, volatility=v, dividend=q)
    # Map to the no-dividend API and apply the chain rule to spot and time.
    carry = exp(-q*t)
    model = GBM(spot=s*carry, volatility=v, drift=r, measure="Q")
    put = EuropeanOption(kind="put", strike=110, maturity=t)
    g = greeks(model, put)
    values = dict(price=black_scholes(model, put), delta=carry*g.delta, gamma=carry**2*g.gamma,
                  vega=g.vega, theta=g.theta+q*model.spot*g.delta, rho=g.rho)
    units = dict(price="USD", delta="shares", gamma="shares per USD", vega="USD per unit vol",
                 theta="USD per calendar year", rho="USD per unit rate")
    return tuple(compare(name, x, reference[name], unit=units[name], tolerance=1e-8,
                         method="Discounted payoff and density derivatives by quadrature",
                         shared="European payoff, flat lognormal Q law and continuous carry",
                         limitation="No volatility surface or hedging error test")
                 for name, x in values.items())


def allocation():
    cov = pd.DataFrame([[.01, .005, 0.], [.005, .04, .01], [0., .01, .09]],
                       index=list("ABC"), columns=list("ABC"))
    weights = optimize(cov, limits=Limits(max_weight=.55))
    slope = minimum_variance_gap(cov, weights, budget=1., cap=.55)
    return (compare("Improving transfer slope", slope, 0., unit="annual variance per weight",
                    method="Feasible pairwise transfers", shared="Covariance, budget and box limits",
                    limitation="No sector, transaction cost or turnover constraints", tolerance=1e-7),)


def households():
    state = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
    shape = .5**np.arange(8)
    step = 1e-5
    plus, minus = (nonlinear(state, sign*step*shape) for sign in (1, -1))
    derivative = (plus.consumption-minus.consumption)/(2*step)
    return (compare("CE24 consumption derivative", sequence_jacobian(state, 8).response(shape),
                    derivative, unit="steady output per quarterly log shock", tolerance=1e-6,
                    method="Opposite nonlinear equilibria and goods clearing",
                    shared="Household grid, transition and steady fit",
                    limitation="Local derivative on this grid. No empirical identification"),)


def issuer():
    account = replace(benchmark()[0], cash=90, current_assets=100, assets=180,
                      equity=140, short_debt=10, current_liabilities=10, long_debt=30)
    p = Plan(orders=5, cancellations=1, output=4, capacity=5, deliveries=3,
             price=30, unit_cost=10, overhead=4, tax=.2, coupon=.1, capex=12,
             depreciation=6, dividend=3, receivables=22, payables=12,
             refinance=15, credit_limit=16, due_next=8)
    result = advance(Position(account, 3, 2, 10), p, date(2024, 3, 31))
    # Cash to equity from the change in cash plus actual distributions.
    cf = result.closing.account.cash - account.cash + p.dividend
    value = dcf([result.fcfe, result.fcfe], .05, terminal_value=100)
    evidence = dict(unit="USD", shared="Opening balances, plan and financing assumptions",
                    limitation="Second payment and liquidation value are scenarios")
    return (compare("Cash to equity", result.fcfe, cf, method="Cash roll-forward", tolerance=0., **evidence),
            compare("Present value", value, cf/1.05+(cf+100)/1.05**2,
                    method="Discounted payment sum", tolerance=1e-10, **evidence))


def custody():
    book = Account(10_100)
    signal, opening, receipt = "2025-01-02T21:00Z", "2025-01-03T14:30Z", "2025-01-03T14:31Z"
    book.approve(Intent("REBALANCE", {"A": 100}), signal, {"A": 100})
    order = book.submit("A", 100, 100, opening)
    book.receive(order, "fill-1", 40, 98, opening, receipt)
    book.cancel(order, receipt)
    book.end(receipt)
    reconstructed = audit(book)
    return (compare("Cash after partial fill", reconstructed["cash"], 10_100-40*(98+1),
                    unit="USD cents", method="Event replay and independent cash budget", tolerance=0.,
                    shared="Recorded fills and fees", limitation="No claim of actual market liquidity"),)


def flagship():
    from examples.monetary_policy_to_execution import generate, run
    from examples.monetary_policy_to_execution.providers import records
    from examples.monetary_policy_to_execution.verify import verify

    with TemporaryDirectory() as folder:
        root = Path(folder)/"feed"
        generate.export(root, quarters=16)
        report = run.study(records(root/"public.jsonl"), quarters=16, rule="optimal", protection="put")
    control = verify(report)
    return (compare("Final wealth", report["final_nav"], control["nav_cents"],
                    unit="USD cents", method="Separate statement, label and trade reconstruction",
                    shared="Public report and policy conventions", tolerance=0.,
                    limitation="Verifies internal consistency, no alpha or execution guarantee"),)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flagship", action="store_true", help="Include companion source project")
    studies = [variance, panel, options, allocation, households, issuer, custody]
    if parser.parse_args().flagship:
        studies.append(flagship)
    results = {fn.__name__: [dict(asdict(c.require()), error=c.error) for c in fn()] for fn in studies}
    print(json.dumps(results, indent=2, allow_nan=False))
