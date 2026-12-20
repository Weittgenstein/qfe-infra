"""CE13. Infer the CE11 informed arrival probability from four noisy signs per market."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.fft import irfft, next_fast_len, rfft
from scipy.integrate import cumulative_trapezoid
from scipy.special import logit
from scipy.stats import binom, binomtest

from .julia_bridge import _encode
from .liquidity import reference
from .structural import benchmark, require

CELLS = ["split", "dissent", "agree", "unanimous"]
TIE_TOL = 1e-13
# Design truth and observation seeds stay outside both the Julia binding function and fit().
DESIGNS = (
    ("clean30", .30, 0., 13001), ("clean60", .60, 0., 13002), ("weak", .60, .40, 13003),
    ("blind", .60, .50, 13004), ("boundary", 0., 0., 13005),
)


def calibration():
    return dict(markets=256, panels=128, simulation_seed=13000, flips=[0., .4, .5],
                grid=(np.arange(321)/400).tolist(), confidence=.90, separation=2.,
                verification_tol=1e-11, quadrature_tol=.002, simulation_tol=.06,
                recovery_bias_tol=.04, recovery_rmse_tol=.12)


def uniforms(p):
    rng = np.random.default_rng(p["simulation_seed"])
    return np.sort(rng.random((p["panels"], p["markets"])), axis=1)


def _closed_form(alpha, flip):
    up = (1+(1-2*flip)*alpha)/2
    down = 1-up
    one = up*down*(up**2+down**2)
    return np.column_stack([6*(up*down)**2, one, 3*one, up**4+down**4])


def verify(p, rows):
    keys = [(f, a) for f in p["flips"] for a in p["grid"]]
    require(isinstance(rows, list) and len(rows) == len(keys) and all(
        isinstance(r, dict) and set(r) == {"flip", "alpha", *CELLS, "smm", "indirect"}
        and all(type(x) in (float, int) and np.isfinite(x) for x in r.values())
        and (r["flip"], r["alpha"]) == key for r, key in zip(rows, keys, strict=True)),
        "Invalid binding function or grid keys")
    frame = pd.DataFrame(rows)
    a, flip = frame.alpha.to_numpy(), frame.flip.to_numpy()
    mass = _closed_form(a, flip)
    n = p["markets"]
    cut = mass.cumsum(axis=1)[:, :3]
    counts = np.array([np.searchsorted(u, cut, side="right") for u in uniforms(p)])
    moment = (1-counts[:, :, 2]/n-counts[:, :, 0]/(3*n)).mean(axis=0)
    auxiliary = -logit((counts[:, :, 1]+.5)/(n+1)).mean(axis=0)
    errors = dict(probability=np.max(abs(frame[CELLS].to_numpy()-mass)),
                  simulation=np.max(abs(frame.smm-moment)),
                  auxiliary=np.max(abs(frame.indirect-auxiliary)))
    # The last step of CE11's reach table independently checks split and unanimous markets.
    anchors = []
    for alpha in (0., .4, .8):
        spec = dict(name="anchor", informed=alpha, cost=0., prior=.5, low=80., high=120.)
        reach = reference(spec, 5).loc[("anchor", 5), "reach"]
        node = frame.loc[(frame.flip == 0) & (frame.alpha == alpha)].iloc[0]
        anchors.extend([abs(node.split-reach[2]), abs(node.unanimous-reach[0]-reach[4])])
    errors["ce11"] = max(anchors)
    require(max(errors.values()) <= p["verification_tol"], "Incorrect structural or simulated distribution")
    return errors


def simulate(alpha, flip, markets, repeats, seed):
    """Make observations independently of the candidate simulator. Expose only reported signs."""
    require(0 <= alpha <= 1 and 0 <= flip <= .5 and markets > 0 and repeats > 0, "Invalid experiment")
    rng = np.random.default_rng(seed)
    shape = (repeats, markets, 4)
    value = rng.choice([-1, 1], size=(*shape[:2], 1))
    signs = np.where(rng.random(shape) < alpha, value, rng.choice([-1, 1], size=shape))
    return np.where(rng.random(shape) < flip, -signs, signs)


def counts(signs, markets):
    x = np.asarray(signs)
    require(x.dtype.kind in "if" and x.ndim == 3 and x.shape[0] > 0 and x.shape[1:] == (markets, 4)
            and np.isin(x, [-1, 1]).all(), "Expected complete four-sign markets")
    net = abs(x.sum(axis=2))
    correct = x[:, :, :3].sum(axis=2)*x[:, :, 3] > 0
    return np.column_stack([event.sum(axis=1) for event in
                            (net == 0, (net == 2) & ~correct, (net == 2) & correct, net == 4)])


def _pair_law(mass, n):
    """Law of sum_j (sum_t sign[j,t])²/4 by polynomial convolution."""
    polynomial = np.zeros((len(mass), 5))
    polynomial[:, [0, 1, 4]] = np.column_stack([mass[:, 0], mass[:, 1]+mass[:, 2], mass[:, 3]])
    size = next_fast_len(4*n+1)
    law = irfft(rfft(polynomial, size)**n, size)[:, :4*n+1]
    require(law.min() > -1e-11 and np.max(abs(law.sum(axis=1)-1)) < 1e-10,
            "Invalid pair statistic distribution")
    law = law.clip(min=0)
    return law/law.sum(axis=1, keepdims=True)


def _nearest(values, binding):
    """First minimum on the ascending grid, preserving exact integer distances."""
    distances = abs(values[:, None]-binding)
    if distances.dtype.kind == "i":
        return distances.argmin(axis=1)
    return (distances <= distances.min(axis=1, keepdims=True)+TIE_TOL).argmax(axis=1)


def _invert(values, law, binding, level):
    """Invert a finite-sample distance test conditional on a frozen simulation bank."""
    distances = abs(values[None, :]-binding[:, None])
    order = np.argsort(distances, axis=1)
    cdf = np.take_along_axis(law, order, axis=1).cumsum(axis=1)
    radius = distances[np.arange(len(law)), order[np.arange(len(law)), (cdf >= level).argmax(axis=1)]]
    # Include the full critical atom, including floating point ties.
    accepted = distances <= radius[:, None]+TIE_TOL
    size = np.sum(law*accepted, axis=1)
    require(size.min() >= level-1e-10, "Mis-sized confidence set")
    return accepted, size


def _posterior(grid, log_likelihood, prior):
    """Continuous-prior integration on the bounded support, using a common likelihood."""
    density = np.exp(log_likelihood-log_likelihood.max(axis=1, keepdims=True))
    if prior == "low":
        u = grid/grid[-1]
        density *= u*(1-u)**4
    elif prior != "flat":
        raise ValueError("Unknown prior")
    mass = cumulative_trapezoid(density, grid, initial=0)
    normalizer = mass[:, -1]
    require(np.isfinite(normalizer).all() and normalizer.min() > 0, "Posterior integration failed")
    mean = cumulative_trapezoid(density*grid, grid)[:, -1]/normalizer
    return mean, mass/normalizer[:, None]


def _intervals(grid, mask):
    """Retain disconnected regions and empty confidence sets in the trial log."""
    intervals = []
    for row in mask:
        switches = np.flatnonzero(np.diff(np.r_[False, row, False]))
        intervals.append([(grid[i], grid[j-1]) for i, j in switches.reshape(-1, 2)])
    return intervals


def fit(p, binding, signs):
    """Estimate using a previously verified binding table at one known reporting error rate."""
    grid, n = np.array(p["grid"]), p["markets"]
    require(len(binding) and binding.flip.eq(binding.flip.iloc[0]).all() and binding.flip.iloc[0] in p["flips"]
            and np.array_equal(binding.alpha, grid), "Mixed or missing grid")
    observed = counts(signs, n)
    mass = binding[CELLS].to_numpy()
    require(mass.min() > 0 and np.max(abs(mass.sum(axis=1)-1)) < p["verification_tol"],
            "Invalid category probabilities")
    level = p["confidence"]
    pair = _pair_law(mass, n)
    agreement = mass[:, 2:].sum(axis=1)
    logit_law = binom.pmf(np.arange(n+1), n, agreement[:, None])
    diagnostics, fits = {}, {}
    specifications = (
        ("smm", pair, (np.arange(4*n+1)/n-1)/3, observed @ [0, 1, 1, 4]),
        ("indirect", logit_law, logit((np.arange(n+1)+.5)/(n+1)), observed @ [0, 0, 1, 1]),
    )
    for method, law, values, index in specifications:
        curve = binding[method].to_numpy()
        expected = np.sum(law*values, axis=1)
        simulation_error = np.max(abs(curve-expected))
        require(simulation_error < p["simulation_tol"], "Insufficient simulation precision")
        shift = np.ptp(expected)/np.sqrt(law[0] @ (values-expected[0])**2)
        status = "unidentified" if shift < 1e-10 else "weak" if shift < p["separation"] else "separated_grid"
        if method == "smm":
            # (sum(T)-n)/(3n) and the panel mean share denominator 3*n*panels.
            values = (np.arange(4*n+1)-n)*p["panels"]
            curve = np.rint(curve*(3*n*p["panels"])).astype(np.int64)
        accepted, size = _invert(values, law, curve, level)
        point = grid[_nearest(values[index], curve)]
        if status == "unidentified":
            # No signal: do not invert sampling noise or report an arbitrary minimizer.
            point[:] = np.nan
            accepted[:] = True
            size[:] = 1.
        diagnostics[method] = dict(status=status, separation=shift, simulation_error=simulation_error,
                                   coverage_min=size.min(), coverage_max=size.max())
        fits[method] = (point, _intervals(grid, accepted[:, index].T), status)

    likelihood = observed @ np.log(mass).T
    for prior in ("flat", "low"):
        name = "bayes_"+prior
        point, cdf = _posterior(grid, likelihood, prior)
        coarse, coarse_cdf = _posterior(grid[::2], likelihood[:, ::2], prior)
        error = np.max(abs(point-coarse))
        tail = (1-level)/2
        limits = np.array([np.interp([tail, 1-tail], row, grid) for row in cdf])
        rough = np.array([np.interp([tail, 1-tail], row, grid[::2]) for row in coarse_cdf])
        quantile_error = np.max(abs(limits-rough))
        require(max(error, quantile_error) < p["quadrature_tol"], "Refine posterior grid")
        status = "prior_only" if binding.flip.iloc[0] == .5 else "posterior"
        diagnostics[name] = dict(status=status, mean_refinement=error, limit_refinement=quantile_error)
        fits[name] = (point, [[tuple(pair)] for pair in limits], status)
    return observed, fits, diagnostics


def score(grid, truth, point, intervals, status):
    """Grade after fitting. Count empty sets against all repetitions, preserving any holes."""
    n = len(point)
    require(n > 0 and len(intervals) == n and truth in grid, "Incomplete run or off-grid truth")
    records = [dict(estimate=value, components=len(regions),
                    intervals=json.dumps(regions, allow_nan=False, separators=(",", ":")),
                    width=sum(hi-lo for lo, hi in regions),
                    covered=any(lo <= truth <= hi for lo, hi in regions))
               for value, regions in zip(point, intervals, strict=True)]
    frame = pd.DataFrame(records)
    hits = int(frame.covered.sum())
    band = binomtest(hits, n).proportion_ci(confidence_level=.95, method="wilson")
    error = frame.estimate.dropna()-truth
    require((len(error) == 0 if status == "unidentified" else len(error) == n)
            and np.isfinite(error).all(), "Unexpected missing estimate")
    summary = dict(status=status, attempted=n, estimates=len(error), truth=truth,
                   bias=error.mean(), rmse=np.sqrt((error**2).mean()),
                   empty=int((frame.components == 0).sum()), disconnected=int((frame.components > 1).sum()),
                   mean_width=frame.width.mean(), hits=hits, coverage=hits/n,
                   wilson_lower=band.low, wilson_upper=band.high)
    return summary, frame.rename_axis("repetition")


def structural_inference_study(**runtime):
    p = calibration()
    draws = uniforms(p).tolist()
    units = dict(market="four one-share orders with one latent value", flip="known error probability",
                 alpha="informed share per arrival", smm="mean sign product", indirect="log odds")
    report, result = benchmark("structural_inference", units, dict(p, uniforms=draws), verify, **runtime)
    del report["parameters"]["uniforms"]
    start = perf_counter()
    binding = pd.DataFrame(result)
    repeats = 500
    trials, metrics, observations, checks, hashes = {}, {}, {}, {}, {}
    for name, truth, flip, seed in DESIGNS:
        signs = simulate(truth, flip, p["markets"], repeats, seed)
        hashes[name] = sha256(signs.astype("i1").tobytes()).hexdigest()
        observed, estimates, checks[name] = fit(p, binding.loc[binding.flip == flip], signs)
        observations[name] = pd.DataFrame(observed, columns=CELLS).rename_axis("repetition")
        for method, fitted in estimates.items():
            key = name, method
            metrics[key], trials[key] = score(p["grid"], truth, *fitted)
            metrics[key].update(flip=flip, pair_slope_at_truth=2*truth*(1-2*flip)**2)
            if name in ("clean30", "clean60"):
                stats = metrics[key]
                require(abs(stats["bias"]) < p["recovery_bias_tol"] and stats["rmse"] < p["recovery_rmse_tol"],
                        "Failed interior parameter recovery")
    keys = ["design", "method"]
    coverage = pd.DataFrame.from_dict(metrics, orient="index").rename_axis(keys)
    report.update(source="synthetic CE11 signs", scipy=scipy.__version__, pandas=pd.__version__,
                  simulation_sha256=sha256(_encode(draws)).hexdigest(), signs_sha256=hashes,
                  designs=[dict(name=k, truth=a, flip=f, seed=s) for k, a, f, s in DESIGNS],
                  repetitions=repeats, inference_seconds=perf_counter()-start, inference_checks=checks)
    return report, dict(binding=binding.set_index(["flip", "alpha"]), coverage=coverage,
                        observations=pd.concat(observations, names=["design"]),
                        trials=pd.concat(trials, names=keys).sort_index())
