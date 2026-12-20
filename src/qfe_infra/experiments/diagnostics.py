"""Search diagnostics on a declared, already mature matrix of one-period net returns."""
from itertools import combinations
from math import e, isfinite, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


_NORMAL = NormalDist()
_EPS = 64*np.finfo(float).eps


def _settings(periods, candidates, blocks, lags, trials, embargo, alpha):
    trials = candidates if trials is None else trials
    if (any(type(x) is not int for x in (periods, candidates, blocks, lags, trials, embargo))
            or not 4 <= blocks <= 16 or blocks % 2 or periods < 4*blocks
            or not 2 <= candidates <= trials or not 0 <= lags < periods
            or not 0 <= embargo <= periods//blocks*(blocks//2)-4
            or type(alpha) not in (int, float) or not 0 < alpha < .5):
        raise ValueError("Invalid search size, block design, embargo, bandwidth or significance")
    return dict(periods=periods, candidates=candidates, trials=trials, blocks=blocks,
                lags=lags, embargo=embargo, alpha=alpha, block_size=periods//blocks,
                discarded_prefix=periods % blocks)


def _expected_max(trials):
    # Bailey & López de Prado, Eq. 2. Use the lower tail to avoid subtractive cancellation.
    p = 1/trials
    return -((1-np.euler_gamma)*_NORMAL.inv_cdf(p) + np.euler_gamma*_NORMAL.inv_cdf(p/e))


def _iid(sharpe, periods, skew, kurt, dispersion, trials):
    variance = 1-skew*sharpe+(kurt-1)*sharpe**2/4
    if variance <= _EPS:
        raise ValueError("Degenerate Sharpe influence variance")
    se = sqrt(variance/(periods-1))
    threshold = dispersion*_expected_max(trials)
    return dict(se=se, threshold=threshold, psr=_NORMAL.cdf(sharpe/se),
                dsr=_NORMAL.cdf((sharpe-threshold)/se))


def _sharpe(mean, sd):
    if (not np.isfinite(mean).all() or not np.isfinite(sd).all()
            or np.any(sd <= _EPS*np.abs(mean))):
        raise ValueError("Degenerate Sharpe denominator in the declared family or a split")
    return mean/sd


def _winners(sr):
    # One deterministic rule for full-sample, CSCV and forward selections.
    best = sr.max(axis=-1, keepdims=True)
    tied = np.abs(sr-best) <= _EPS*np.maximum(1., np.abs(best))
    return np.argmax(tied, axis=-1), tied.sum(axis=-1)


def _pairs(training, testing):
    winner, ties = _winners(training)
    idx = np.arange(len(winner)), winner
    selected = testing[idx]
    diff = testing-selected[:, None]
    tolerance = _EPS*np.maximum(1., np.abs(selected[:, None]))
    test_ties = (np.abs(diff) <= tolerance).sum(axis=1)
    rank = (diff < -tolerance).sum(axis=1)+(1+test_ties)/2
    logit = np.log(rank/(testing.shape[1]+1-rank))
    return dict(winner=winner, train_ties=ties, train_sharpe=training[idx],
                test_sharpe=selected, test_ties=test_ties, test_rank=rank, logit=logit)


def _splits(x, settings, subsets):
    s, w = settings["blocks"], settings["block_size"]
    half, trim = s//2, settings["discarded_prefix"]
    data = x[trim:].reshape(s, w, -1)
    means = data.mean(axis=1)
    centered_ss = ((data-means[:, None, :])**2).sum(axis=1)
    # Combine within- and between-block variation, avoiding raw sum-of-squares cancellation.
    ratios = np.empty((len(subsets), x.shape[1]))
    for start in range(0, len(subsets), 128):
        ids = subsets[start:start+128]
        group = means[ids]
        overall = group.mean(axis=1)
        ss = centered_ss[ids].sum(axis=1)+w*((group-overall[:, None, :])**2).sum(axis=1)
        ratios[start:start+len(ids)] = _sharpe(overall, np.sqrt(ss/(w*half-1)))
    # In lexicographic order, reversing the half-size subsets gives their complements.
    cscv = _pairs(ratios, ratios[::-1])

    train = np.stack([x[i-half*w:i-settings["embargo"]] for i in range(trim+half*w, len(x), w)])
    test = data[half:]
    forward = _pairs(_sharpe(train.mean(axis=1), train.std(axis=1, ddof=1)),
                     _sharpe(test.mean(axis=1), test.std(axis=1, ddof=1)))
    means = test.mean(axis=1)
    forward["test_mean"] = means[np.arange(half), forward["winner"]]
    forward["baseline_mean"] = means[:, 0]
    forward["difference"] = forward["test_mean"]-forward["baseline_mean"]
    return cscv, forward


def _bartlett(scores, lags):
    """Long-run variances on the original observation grid, using a common T divisor."""
    centered = scores-scores.mean(axis=0)
    result = np.einsum("tn,tn->n", centered, centered)
    for lag in range(1, lags+1):
        cross = np.einsum("tn,tn->n", centered[lag:], centered[:-lag])
        result += 2*(1-lag/(lags+1))*cross
    return result/len(scores)


def _selection(x, ratios, settings):
    n, k = x.shape
    chosen, tied = _winners(ratios)
    s = float(ratios[chosen])
    dispersion = float(ratios.std(ddof=1))
    if dispersion <= _EPS*max(1., abs(s)):
        raise ValueError("No dispersion among candidate Sharpes")
    z = (x-x.mean(axis=0))/x.std(axis=0)
    selected = z[:, chosen]
    skew = float(np.mean(selected**3))
    kurt = float(np.mean(selected**4))
    iid = _iid(s, n, skew, kurt, dispersion, settings["trials"])
    influence = selected-s*(selected**2-1)/2
    # Under the zero-mean joint null the Sharpe influence reduces to z.
    market = z.mean(axis=1)
    lrv = _bartlett(np.column_stack([influence, market, z]), settings["lags"])
    if lrv[0] <= _EPS or not np.isfinite(lrv).all():
        raise ValueError("Degenerate Sharpe influence variance")
    robust_se = sqrt(lrv[0]/(n-1))
    # Exchangeable Gaussian sensitivity. Centering a vector of trials removes the
    # common component, leaving variance scale (diagonal - off diagonal).
    diag = float(lrv[2:].mean())
    off_diag = float((k*lrv[1]-diag)/(k-1))
    joint_threshold = sqrt(max(diag-off_diag, 0.)/(n-1))*_expected_max(settings["trials"])
    return dict(
        winner=int(chosen), winner_ties=int(tied), sharpe=s, skewness=skew, kurtosis=kurt,
        **iid, sharpe_std=dispersion, threshold_joint=joint_threshold,
        se_hac=robust_se, average_correlation=float((k*np.mean(market**2)-1)/(k-1)),
        null_lrv=diag, null_cross_lrv=off_diag,
        dsr_hac=_NORMAL.cdf((s-iid["threshold"])/robust_se),
        dsr_joint=_NORMAL.cdf((s-joint_threshold)/robust_se),
    )


def _study(x, settings, subsets):
    means, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    ratios = _sharpe(means, sd)
    result = _selection(x, ratios, settings)
    cscv, forward = _splits(x, settings, subsets)
    logit = cscv["logit"]
    low = float(np.mean(logit < 0))
    high = float(np.mean(logit <= 0))
    result.update(pbo=high, pbo_strict=low, pbo_mid=(low+high)/2,
                  median_ties=int((logit == 0).sum()), combinations=len(logit),
                  walk_mean_difference=float(forward["difference"].mean()),
                  walk_below_or_equal=float(np.mean(forward["logit"] <= 0)))
    alpha = settings["alpha"]
    result["flags"] = {name: result[name] >= 1-alpha for name in ("psr", "dsr", "dsr_hac", "dsr_joint")}
    result["flags"].update(pbo=high <= alpha, joint_gate=high <= alpha and result["flags"]["dsr_joint"])
    return result, cscv, forward, zip(means, sd, ratios, strict=True)


def _records(pairs, names):
    for i in range(len(pairs["winner"])):
        row = {key: values[i].item() for key, values in pairs.items()}
        row["winner"] = names[row["winner"]]
        yield row


def diagnostics(returns, *, blocks=8, lags=5, trials=None, embargo=0, alpha=.05, as_of=None):
    """Report selection diagnostics and a separate trailing-window comparison.

    The input index is the realization/maturity clock. The caller owns the declared
    calendar and net-return construction. Selection on the entire prefix and CSCV
    are retrospective. Only the forward rows restrict training to preceding data.
    """
    if (not isinstance(returns, pd.DataFrame) or not isinstance(returns.index, pd.DatetimeIndex)
            or str(returns.index.tz) != "UTC" or returns.index.hasnans
            or not returns.index.is_monotonic_increasing or not returns.index.is_unique
            or not returns.columns.is_unique
            or any(type(c) is not str or not c.strip() for c in returns)):
        raise ValueError("Expected ordered unique UTC dates and distinct candidate names")
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Expected a valid information cutoff")
        if cutoff.tz is None:
            cutoff = cutoff.tz_localize("UTC")
        returns = returns.loc[returns.index <= cutoff]
    settings = _settings(*returns.shape, blocks, lags, trials, embargo, alpha)
    if any(t.kind not in "iuf" for t in returns.dtypes):
        raise ValueError("Expected numeric return columns")
    values = returns.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("All declared returns must be finite")
    half = blocks//2
    subsets = np.array(list(combinations(range(blocks), half)))
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            report, pairs, forward, summary = _study(values, settings, subsets)
    except FloatingPointError as exc:
        raise ValueError("Return panel outside numerical range") from exc

    names, dates = list(returns), returns.index
    trim, w = settings["discarded_prefix"], settings["block_size"]
    report.update(settings, winner=names[report["winner"]], baseline=names[0],
                  start=dates[0].isoformat(), end=dates[-1].isoformat(),
                  scores=[dict(candidate=name, mean=float(m), sd=float(sd), sharpe=float(sr))
                          for name, (m, sd, sr) in zip(names, summary, strict=True)])
    report["block_calendar"] = [
        dict(block=i, start=dates[trim+i*w].isoformat(), end=dates[trim+(i+1)*w-1].isoformat())
        for i in range(blocks)]
    report["cscv"] = [
        dict(row, train_blocks=ids.tolist(), test_blocks=test.tolist())
        for row, ids, test in zip(_records(pairs, names), subsets, subsets[::-1], strict=True)]
    report["walk_forward"] = [
        dict(row, train_start=dates[i-half*w].isoformat(), train_end=dates[i-embargo-1].isoformat(),
             test_start=dates[i].isoformat(), test_end=dates[i+w-1].isoformat())
        for row, i in zip(_records(forward, names), range(trim+half*w, len(values), w), strict=True)]
    return report


def _noise(rng, paths, periods, candidates, rho, ar):
    """Independent replications of a stationary Gaussian AR(1) with common innovations."""
    batch = max(1, min(64, 1_000_000//(periods*(candidates+1))))
    for start in range(0, paths, batch):
        shocks = rng.normal(size=(min(batch, paths-start), periods, candidates+1))
        values = sqrt(rho)*shocks[:, :, :1]+sqrt(1-rho)*shocks[:, :, 1:]
        if ar:
            values[:, 1:] *= sqrt(1-ar*ar)
            for t in range(1, periods):
                values[:, t] += ar*values[:, t-1]
        yield from values


def _rate(count, n):
    """Wilson 95% interval over independent paths, never over overlapping CSCV splits."""
    z = _NORMAL.inv_cdf(.975)
    p = count/n
    d = 1+z*z/n
    center = (p+z*z/(2*n))/d
    half = z*sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return dict(count=count, rate=p, lower=center-half if count else 0.,
                upper=center+half if count < n else 1.)


def calibrate(*, periods, candidates=12, paths=500, rho=.5, ar=.3, seed=2501,
              blocks=8, lags=5, trials=None, embargo=0, alpha=.05):
    """Repeat the complete fixed-column search under a joint null, including winner selection."""
    settings = _settings(periods, candidates, blocks, lags, trials, embargo, alpha)
    if (type(paths) is not int or paths < 1 or type(seed) is not int or seed < 0
            or any(type(x) not in (int, float) or not isfinite(x) for x in (rho, ar))
            or not 0 <= rho < 1 or not -1 < ar < 1):
        raise ValueError("Invalid simulation settings")
    subsets = np.array(list(combinations(range(blocks), blocks//2)))
    rows = []
    rng = np.random.default_rng(seed)
    for i, x in enumerate(_noise(rng, paths, periods, candidates, rho, ar)):
        result, _, _, _ = _study(x, settings, subsets)
        flags = result.pop("flags")
        rows.append(dict(result, path=i, **{f"flag_{key}": value for key, value in flags.items()}))
    rates = {key: _rate(sum(row[f"flag_{key}"] for row in rows), paths) for key in flags}
    return dict(settings, simulations=paths, rho=rho, ar=ar, seed=seed,
                mean_pbo=float(np.mean([row["pbo"] for row in rows])), rates=rates, paths=rows)
