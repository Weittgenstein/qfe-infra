"""Fixed, synthetic P/Q and European price convergence checks."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from math import exp, sqrt
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .._reports import save_tables
from ..stochastic import GBM, brownian_increments
from .difference import finite_difference
from .european import EuropeanOption, black_scholes, monte_carlo


_P = GBM(spot=100, volatility=.2, measure="P", drift=.08)
_Q = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
_TIMES = [0., .125, .25, .5, 1.]
_CORR = [[1., -.4], [-.4, 1.]]
_PATHS = 65536
_COUNTS = (4096, 16384, 65536, 262144)
_REPEATS = 16


@dataclass
class PricingStudy:
    summary: dict
    tables: dict[str, pd.DataFrame]


def _process_checks(seed):
    dw = brownian_increments(_TIMES, paths=_PATHS, seed=seed, correlation=_CORR)
    replay = brownian_increments(_TIMES, paths=_PATHS, seed=seed, correlation=_CORR)
    z = (dw / np.sqrt(np.diff(_TIMES))[None, :, None]).reshape(_PATHS, -1)
    expected = np.kron(np.eye(len(_TIMES) - 1), _CORR)
    sample = np.cov(z.T)
    errors = sample - expected
    cov_se = np.sqrt((1 + expected**2) / (_PATHS - 1))
    covariance = pd.DataFrame([dict(interval_a=i//2, factor_a=i%2, interval_b=j//2, factor_b=j%2,
                                    target=expected[i, j], observed=sample[i, j], se=cov_se[i, j],
                                    z=errors[i, j]/cov_se[i, j])
                               for i, j in zip(*np.triu_indices(len(expected)))])

    physical = _P.paths(_TIMES, dw[:, :, 0])
    discounted = _Q.paths(_TIMES, dw[:, :, 0]) * np.exp(-_Q.rate * np.array(_TIMES))
    records = []

    def moment(name, t, values, target, group="all"):
        se = values.std(ddof=1) / sqrt(len(values))
        mean = values.mean()
        records.append(dict(statistic=name, end_year=t, conditioning=group, paths=len(values),
                            target=target, observed=mean, se=se, z=(mean-target)/se))

    for i, t in enumerate(_TIMES[1:], start=1):
        mean, variance = _P.moments(t)
        moment("P_mean", t, physical[:, i], mean)
        moment("P_variance", t, (physical[:, i] - mean)**2, variance)
        moment("Q_discounted", t, discounted[:, i], _Q.spot)
        if i > 1:
            high = discounted[:, i-1] >= _Q.spot
            change = discounted[:, i] - discounted[:, i-1]
            for name, mask in [("prior_below_spot", ~high), ("prior_at_or_above_spot", high)]:
                moment("Q_discounted_increment", t, change[mask], 0., name)
    return covariance, pd.DataFrame(records), dict(
        replay=np.array_equal(dw, replay), max_abs_increment_mean_z=float(abs(z.mean(axis=0)).max()*sqrt(_PATHS)),
        increments_sha256=sha256(dw.astype("<f8", copy=False).tobytes()).hexdigest())


def _sampling(option, reference, seeds):
    records, repeats = [], []
    for paths in _COUNTS:
        samples = [monte_carlo(_Q, option, paths=paths, seed=seed) for seed in seeds]
        if any(s.standard_error is None for s in samples):
            raise ArithmeticError("No observed sample variation in the benchmark")
        for i, sample in enumerate(samples):
            repeats.append(dict(kind=option.kind, paths=paths, replicate=i, seed=sample.seed,
                                price=sample.price, se=sample.standard_error, error=sample.price-reference))
        first = samples[0]
        rmse = np.sqrt(np.mean([(s.price-reference)**2 for s in samples]))
        records.append(dict(kind=option.kind, paths=paths, seed=first.seed, price=first.price,
                            positive_payoffs=first.positive_payoffs, se=first.standard_error,
                            lower_95=first.interval_95[0], upper_95=first.interval_95[1],
                            analytic=reference, error=first.price-reference,
                            z=(first.price-reference)/first.standard_error, replicate_rmse=rmse,
                            rms_se=np.sqrt(np.mean([s.standard_error**2 for s in samples]))))
    return pd.DataFrame(records), pd.DataFrame(repeats)


def _grids(option, reference):
    records = []
    fine = finite_difference(_Q, option, space_steps=640, time_steps=1024, log_width=2.)

    def price(axis, space, time, width, target):
        value = finite_difference(_Q, option, space_steps=space, time_steps=time, log_width=width)
        records.append(dict(kind=option.kind, axis=axis, space_steps=space, time_steps=time,
                            log_width=width, dx=2*width/space, dt=option.maturity/time, price=value,
                            analytic=reference, error=value-reference, comparison=target,
                            comparison_error=value-target))
        return value

    for space in (80, 160, 320, 640):
        base = price("space", space, 256, 2., reference)
    for time in (8, 16, 32, 64):
        price("time", 640, time, 2., fine)
    price("domain", 960, 256, 3., base)
    return pd.DataFrame(records)


def _slope(x, error):
    if (error == 0).any():
        return None  # An exactly zero error has no finite logarithm.
    return float(np.polyfit(np.log(x), np.log(np.abs(error)), 1)[0])


def run_study(*, seed=160401) -> PricingStudy:
    """Run fixed model and grid choices. Only the root random seed may vary."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    streams = np.random.SeedSequence(seed).spawn(_REPEATS + 1)
    process_seed, *seeds = [int(stream.generate_state(1, dtype=np.uint64)[0]) for stream in streams]
    cov, moments, process = _process_checks(process_seed)
    process.update(max_abs_covariance_z=float(cov.z.abs().max()), max_abs_moment_z=float(moments.z.abs().max()))
    checks = dict(seed_replay=process["replay"], increments=process["max_abs_increment_mean_z"] < 5,
                  covariance=process["max_abs_covariance_z"] < 5, moments=process["max_abs_moment_z"] < 5)
    prices, simulations, replicates, grids = {}, [], [], []
    for kind in ("call", "put"):
        option = EuropeanOption(kind=kind, strike=100, maturity=1)
        reference = black_scholes(_Q, option)
        mc, repeats = _sampling(option, reference, seeds)
        replicates.append(repeats)
        fd = _grids(option, reference)
        simulations.append(mc)
        grids.append(fd)
        space, time = fd[fd.axis == "space"], fd[fd.axis == "time"]
        p = dict(analytic=reference, monte_carlo=float(mc.price.iloc[-1]), se=float(mc.se.iloc[-1]),
                 finite_difference=float(space.price.iloc[-1]), error=float(space.error.iloc[-1]),
                 sampling_slope=_slope(mc.paths, mc.rms_se), rmse_slope=_slope(mc.paths, mc.replicate_rmse),
                 space_order=_slope(space.dx, space.error), time_order=_slope(time.dt, time.comparison_error))
        prices[kind] = p
        checks[kind + "_sampling"] = bool(mc.z.abs().max() < 5 and -.55 < p["sampling_slope"] < -.45)
        checks[kind + "_space"] = (abs(p["error"]) < .001 and p["space_order"] is not None
                                   and 1.9 < p["space_order"] < 2.1)
        checks[kind + "_time"] = bool(abs(time.comparison_error.iloc[-1]) < .0002
                                      and p["time_order"] is not None and 1.9 < p["time_order"] < 2.1)
        checks[kind + "_domain"] = bool(abs(fd.comparison_error.iloc[-1]) < 1e-9)

    parity = _Q.spot - option.strike * exp(-_Q.rate * option.maturity)
    parity_error = float(np.max(abs(grids[0].price - grids[1].price - parity)))
    checks["pde_parity"] = parity_error < 1e-10
    source = Path(__file__).parent
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in
              [source.parent / "stochastic.py", *sorted(source.glob("*.py"))]}
    summary = dict(synthetic=True, currency="USD", time_unit="year", numeraire="money market",
                   models=dict(P=asdict(_P), Q=asdict(_Q)), dividends=0, strike=option.strike,
                   maturity=option.maturity, seed=seed, rng="PCG64", process_seed=process_seed,
                   process_paths=_PATHS, times=list(_TIMES), correlation=[list(row) for row in _CORR],
                   mc_seeds=seeds,
                   process=process, prices=prices, max_pde_parity_error=parity_error,
                   versions=dict(python=platform.python_version(), numpy=version("numpy"),
                                 pandas=version("pandas"), scipy=version("scipy")),
                   source_sha256=hashes, checks=checks, passed=all(checks.values()))
    tables = dict(covariance=cov, moments=moments, monte_carlo=pd.concat(simulations, ignore_index=True),
                  replicates=pd.concat(replicates, ignore_index=True),
                  finite_difference=pd.concat(grids, ignore_index=True))
    return PricingStudy(summary, tables)


def save_study(study, root):
    return save_tables(root, study.summary, study.tables)
