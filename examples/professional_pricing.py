"""Can a smile improve interpolation, and when are Monte Carlo intervals useful?"""
import argparse
from datetime import date
from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from qfe_infra._reports import save_tables
from qfe_infra.derivatives import (DiscountCurve, EuropeanOption, OptionQuote, ParRate,
                                   black_scholes, calibrate_surface, monte_carlo)
from qfe_infra.derivatives.claims import arithmetic_average, exercise_tree
from qfe_infra.derivatives.dated import Heston, quantlib_check
from qfe_infra.derivatives.smile import Mixture, fit_smile
from qfe_infra.stochastic import GBM


def market():
    t = "2023-12-01T19:00:00Z"
    stamp = dict(observed_at=t, published_at=t, available_at=t, revision="initial")
    dates = (date(2024, 1, 1), date(2024, 5, 1), date(2025, 1, 31))
    quotes = tuple(ParRate(**stamp, payments=dates[:i+1], rate=r)
                   for i, r in enumerate([-.02, .012, .021]))
    curve = DiscountCurve(as_of=t, quotes=quotes)
    law = Mixture(curve=curve, spot=100., vols=(.12, .25, .46), weights=(.5, .35, .15))
    sample = []
    for d in dates[1:]:
        for k in range(70, 135, 5):
            for kind in ("call", "put"):
                terms = dict(expiry=d, strike=k, kind=kind)
                sample.append(OptionQuote(**stamp, **terms, premium=law.price(**terms)))
    return curve, sample


def coverage(model, *, repeats, paths):
    records = []
    for k in (100., 150., 180., 200.):
        option = EuropeanOption(kind="call", strike=k, maturity=1.)
        target = black_scholes(model, option)
        for sampling in ("plain", "importance"):
            runs = [monte_carlo(model, option, paths=paths, seed=i, sampling=sampling)
                    for i in range(repeats)]
            report = [r for r in runs if r.interval_95 is not None]
            raw = [r for r in runs if r.standard_error is not None]
            covered = sum(r.interval_95[0] <= target <= r.interval_95[1] for r in report)
            interval = binomtest(covered, len(report)).proportion_ci(method="wilson") if report else None
            records.append(dict(strike=k, sampling=sampling, target=target,
                                rmse=sqrt(np.mean([(r.price-target)**2 for r in runs])),
                                raw=len(raw), raw_covered=sum(abs(r.price-target) <=
                                    1.959963984540054*r.standard_error for r in raw),
                                reported=len(report), covered=covered,
                                low=interval.low if interval else None,
                                high=interval.high if interval else None))
    return pd.DataFrame(records)


def study(*, repeats=1000, paths=1000, quantlib=False):
    curve, quotes = market()
    train = [q for q in quotes if q.strike % 10 == 0]
    test = [q for q in quotes if q.strike % 10 != 0]
    # Equal forward, different regime grid from the generator.
    model = fit_smile(curve, spot=100, quotes=train, vols=(.13, .23, .48))
    baseline = calibrate_surface(curve, spot=100, quotes=quotes,
                                 held_out=[q.key[:2] for q in test])
    errors = [model.model.price(expiry=q.expiry, kind=q.kind, strike=q.strike) - q.premium
              for q in test]
    q = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
    option = EuropeanOption(kind="put", strike=100, maturity=1.)
    asian = [arithmetic_average(q, option, times=np.linspace(0., 1., 13), paths=20000,
                                seed=118, control=c) for c in (False, True)]
    summary = dict(as_of=curve.as_of.isoformat(), repeats=repeats, paths=paths,
                   flat_rmse=baseline.holdout_rmse, mixture_rmse=sqrt(np.mean(np.square(errors))),
                   weights=model.model.weights, condition=model.condition_number,
                   american=exercise_tree(q, option, steps=1024),
                   asian_prices=[r.price for r in asian], asian_se=[r.standard_error for r in asian])
    if quantlib:
        summary["curve"] = quantlib_check(curve, [(date(2024, 2, 29), 2.), (curve.dates[-1], 102.)])
        stochastic = Heston(initial=.04, mean=.04, reversion=2., vol_of_variance=.3, correlation=-.5)
        summary["heston_call"] = stochastic.price(curve, spot=100, expiry=curve.dates[-1],
                                                  kind="call", strike=100)
    return summary, {"coverage": coverage(q, repeats=repeats, paths=paths)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/professional_pricing")
    parser.add_argument("--quantlib", action="store_true")
    args = parser.parse_args()
    print(save_tables(args.output_dir, *study(quantlib=args.quantlib)) / "summary.json")
