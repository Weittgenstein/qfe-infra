"""Conditional prices of risk, refitted block inference and dated vintage replay."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .empirical import Design, EmpiricalStudy, _panels
from .french import MonthlySample, replication
from .moments import linear_sdf


DEFAULT = Design(draws=399, block=24, seed=4601)
_MODELS = ("market", "constant", "conditional")
_CONTRASTS = ("constant_minus_market", "conditional_minus_constant")


def _windows(a, length):
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(a, length, axis=0), -1, 1)


def _least_squares(x, y):
    """Joint SVD for a stack of small, fully identified regressions."""
    u, sigma, vt = np.linalg.svd(x, full_matrices=False)
    if (sigma[:, -1] <= np.finfo(float).eps * max(x.shape[1:]) * sigma[:, 0]).any():
        raise ValueError("Rank-deficient risk pricing design")
    coef = vt.transpose(0, 2, 1) @ ((u.transpose(0, 2, 1) @ y) / sigma[:, :, None])
    return coef, sigma[:, 0] / sigma[:, -1]


def _fit(r, held, f, d, state_window):
    """Return forecasts through the last visible observation plus gap plus one month."""
    b, p, g = d.beta_window, d.price_window, d.release_gap
    if (type(state_window) is not int or not 1 <= state_window <= b - g or
            b <= f.shape[1]+1 or r.shape[1] <= f.shape[1] or p < 3 or len(f) < b+p):
        raise ValueError("Insufficient windows or assets for conditional pricing")
    if not np.isfinite(r).all() or not np.isfinite(f).all():
        raise ValueError("Missing risk-price training returns or factor")
    # Stack all portfolios for the first pass. A missing held-out month
    # invalidates only that portfolio's beta on windows containing the gap.
    y = _windows(np.column_stack([r, held]), b)
    x = _windows(np.column_stack([np.ones(len(f)), f]), b)
    out = {}
    for label, width in (("market", 1), ("constant", f.shape[1])):
        first, time_cond = _least_squares(x[:, :, :width+1], y)
        beta = first[:, 1:, :].transpose(0, 2, 1)
        # Prices at u use training exposures ending at u-1.
        price, cross_cond = _least_squares(beta[:-1, :r.shape[1]], r[b:, :, None])
        prices = _windows(price[:, :, 0], p)
        mean = prices.mean(axis=1)
        exposures = beta[p:, r.shape[1]:]
        out[label] = (exposures @ mean[:, :, None])[:, :, 0]
    # Price u is conditioned on the state observable at u-1. Today's
    # conditional mean uses precisely the same lag as the training states.
    rolling = _windows(f[:, 0], state_window).mean(axis=1)
    states = _windows(rolling[b-g-state_window:len(rolling)-g], p+1)
    z = states[:, :-1]
    centered = z-z.mean(axis=1, keepdims=True)
    ss = (centered**2).sum(axis=1)
    valid = ss > np.finfo(float).eps * np.maximum(1., (z*z).sum(axis=1))
    slope = np.full_like(mean, np.nan)
    slope[valid] = np.einsum("ij,ijk->ik", centered[valid], prices[valid]) / ss[valid, None]
    conditional = mean + slope * (rolling[b+p-state_window:]-z.mean(axis=1))[:, None]
    out["conditional"] = (exposures @ conditional[:, :, None])[:, :, 0]
    out.update(prices=mean, conditional_prices=conditional, slope=slope,
               state=rolling[b+p-state_window:], cross_condition=_windows(cross_cond, p).max(axis=1),
               beta_condition=time_cond[p:], identified=valid)
    return out


def _score(out, actual):
    estimates = np.stack([out[label][:len(actual)] for label in _MODELS], axis=1)
    keep = np.isfinite(estimates).all(axis=(1, 2)) & np.isfinite(actual).all(axis=1)
    if keep.sum() < 2:
        raise ValueError("Insufficient common monthly scores")
    errors = actual[keep, None, :] - estimates[keep]
    levels = np.column_stack([np.sqrt((errors.mean(axis=0)**2).mean(axis=1)),
                              np.sqrt((errors**2).mean(axis=(0, 2)))])
    return levels, keep


def _calendar(out, dates, factor_names, asset_names, actual, design):
    d = design
    first = d.beta_window+d.price_window+d.release_gap
    targets = dates[first:].rename("target")
    levels, keep = _score(out, actual)
    n = len(targets)
    calendar = pd.DataFrame(dict(formation=dates[first-1:-1],
                                 latest=dates[first-1-d.release_gap:len(dates)-1-d.release_gap],
                                 observed=np.isfinite(actual).sum(axis=1), scored=keep), index=targets)
    for name in ("state", "identified", "cross_condition", "beta_condition"):
        calendar[name] = out[name][:n]
    idx = pd.MultiIndex.from_product([targets, asset_names], names=["target", "asset"])
    forecasts = pd.DataFrame({k: out[k][:n].ravel() for k in _MODELS}, index=idx)
    forecasts["actual"] = actual.ravel()
    forecasts["scored"] = np.repeat(keep, len(asset_names))
    tables = dict(calendar=calendar, forecasts=forecasts)
    for name in ("prices", "conditional_prices", "slope"):
        tables[name] = pd.DataFrame(out[name][:n], index=targets, columns=factor_names)
    summary = dict(design=asdict(d), candidate_months=n, matched_months=int(keep.sum()),
                   unidentified_months=int((~calendar.identified).sum()),
                   first_scored=targets[keep][0].isoformat(), last_scored=targets[keep][-1].isoformat(),
                   max_cross_condition=float(calendar.cross_condition.max()),
                   levels={name: dict(pricing=float(a), rmse=float(b))
                           for name, (a, b) in zip(_MODELS, levels, strict=True)})
    return summary, tables, levels


def conditional_pricing(training_excess, test_excess, factors, *, design=DEFAULT,
                        state_window=12, as_of=None) -> EmpiricalStudy:
    """Single vintage. Factor 1 is the market. Refit both passes on every joint calendar draw."""
    training, held, f = _panels(training_excess, test_excess, factors, as_of)
    d = design
    first = d.beta_window + d.price_window + d.release_gap
    if len(f)-first <= d.block or f.shape[1] < 2:
        raise ValueError("Need multiple factors and more candidate dates than one block")
    r, y, x = [t.to_numpy() for t in (training, held, f)]
    out = _fit(r, y, x, d, state_window)
    summary, tables, levels = _calendar(out, f.index, f.columns, held.columns, y[first:], d)
    if summary["matched_months"] <= d.block:
        raise ValueError("Too few matched dates for block inference")
    rng = np.random.default_rng(d.seed)
    draws = []
    for _ in range(d.draws):
        starts = rng.integers(len(f), size=(len(f)+d.block-1)//d.block)
        idx = (starts[:, None]+np.arange(d.block)).ravel()[:len(f)] % len(f)
        # Resample the joint input, including missing returns. Failing to
        # estimate or score a draw stops inference instead of deleting it.
        path = _fit(r[idx], y[idx], x[idx], d, state_window)
        scores, mask = _score(path, y[idx[first:]])
        draws.append([*np.diff(scores, axis=0).ravel(), mask.sum(),
                      *path["prices"][:len(mask)][mask].mean(axis=0)])
    names = [f"{k}_{m}" for k in _CONTRASTS for m in ("pricing", "rmse")]
    tables["refits"] = pd.DataFrame(draws, columns=[*names, "months", *["price_"+k for k in f]])
    changes = np.diff(levels, axis=0).ravel()
    values = np.asarray(draws)[:, :len(names)]
    # Simultaneous basic bootstrap bands in the common unit of monthly return.
    critical = float(np.quantile(np.max(abs(values-changes), axis=1), .95, method="higher"))
    prices = tables["prices"].loc[tables["calendar"].scored].mean()
    boot = np.asarray(draws)[:, -len(f.columns):]
    tables["price_covariance"] = pd.DataFrame(np.cov(boot.T), f.columns, f.columns)
    low, high = np.quantile(boot, [.025, .975], axis=0)
    estimates = {k: dict(mean=float(p), lower=float(a), upper=float(b))
                 for k, p, a, b in zip(f, prices, low, high, strict=True)}
    summary.update(state_window=state_window, simultaneous_95_radius=critical,
                   risk_prices=estimates, risk_price_covariance=tables["price_covariance"].to_dict(),
                   changes={k: dict(change=float(v), lower=float(v-critical), upper=float(v+critical))
                            for k, v in zip(names, changes, strict=True)})
    return EmpiricalStudy(summary, tables)


@dataclass(frozen=True)
class Vintage:
    """A complete, dated panel snapshot. All returns are in excess of the same cash series."""
    known: pd.Timestamp
    training: pd.DataFrame
    held: pd.DataFrame
    factors: pd.DataFrame


def vintage_pricing(vintages, *, as_of, design=DEFAULT, state_window=12) -> EmpiricalStudy:
    """Use last available revisions for fitting and first observed targets for scoring."""
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        raise ValueError("A timezone-aware cutoff is required")
    seen, inputs, realized = set(), [], {}
    for vintage in vintages:
        stamp = pd.Timestamp(vintage.known)
        if stamp.tzinfo is None:
            raise ValueError("A timezone-aware receipt is required")
        if stamp > cutoff:
            continue
        if stamp in seen:
            raise ValueError("Ambiguous vintage receipt time")
        seen.add(stamp)
        inputs.append((stamp.tz_convert("UTC"), vintage))
    inputs.sort(key=lambda pair: pair[0])
    if not inputs:
        raise ValueError("No eligible vintages")
    d = design
    first = d.beta_window + d.price_window + d.release_gap
    axes = None
    for stamp, vintage in inputs:
        training, held, f = _panels(vintage.training, vintage.held, vintage.factors, None)
        current = (f.index[0], tuple(training), tuple(held), tuple(f))
        if (axes is not None and current != axes or f.index[-1] > stamp or f.shape[1] < 2):
            raise ValueError("Inconsistent vintage axes or future observation")
        axes = current
        for month, row in zip(f.index, held.to_numpy(), strict=True):
            if month not in realized:
                realized[month] = (stamp, row.copy())
            else:
                original = realized[month][1]
                added = np.isnan(original) & np.isfinite(row)
                if added.any():
                    original[added] = row[added]
                    realized[month] = (stamp, original)
    dates = pd.date_range(axes[0], max(realized), freq=pd.offsets.MonthEnd())
    if len(dates) <= first:
        raise ValueError("No eligible target")
    snapshots = pd.DatetimeIndex([stamp for stamp, _ in inputs])
    selected = snapshots.searchsorted(dates[first-1:-1], side="right")-1
    output = {}
    used, observed, actual = [], [], []
    for i, j in enumerate(selected):
        receipt, row = realized[dates[first+i]]
        actual.append(row)
        observed.append(receipt)
        stop = first + i - d.release_gap
        if j < 0 or len(inputs[j][1].training) < stop:
            used.append(pd.NaT)
            continue
        stamp, vintage = inputs[j]
        used.append(stamp)
        # Limit the solve to this target's two trailing windows, even
        # if the chosen vintage includes more recent observations.
        frames = (vintage.training, vintage.held, vintage.factors)
        fit = _fit(*(frame.iloc[i:stop].to_numpy(dtype=float) for frame in frames), d, state_window)
        if not output:
            output = {k: np.full((len(selected), *v.shape[1:]), np.nan) for k, v in fit.items()}
            output["identified"] = np.zeros(len(selected), dtype=bool)
        for key, values in fit.items():
            output[key][i] = values[0]
    if not output:
        raise ValueError("No complete fitting window")
    summary, tables, _ = _calendar(output, dates, f.columns, held.columns, np.array(actual), d)
    tables["calendar"]["fit_receipt"] = used
    tables["calendar"]["target_receipt"] = observed
    summary.update(state_window=state_window, as_of=cutoff.isoformat(),
                   missing_vintage=int(pd.isna(np.array(used, dtype=object)).sum()), vintages=len(inputs))
    return EmpiricalStudy(summary, tables)


def scaled_sdf(training, held, factors, *, split, state_window=12, release_gap=1, lags=11):
    """Freeze a scaled-factor GMM kernel before evaluating subsequent industry Euler errors."""
    r, y, f = _panels(training, held, factors, None)
    if (type(release_gap) is not int or release_gap < 0 or type(state_window) is not int
            or state_window < 1 or not np.isfinite(f.to_numpy()).all()):
        raise ValueError("Invalid SDF state window, publication gap or factor")
    end = pd.Timestamp(split)
    if end not in f.index:
        raise ValueError("Need a recorded UTC month-end split")
    state = f.iloc[:, 0].rolling(state_window).mean().shift(1+release_gap)
    state = state.iloc[state_window+release_gap:]
    scale = state.loc[:end].std()
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Constant or missing training state")
    state = (state-state.loc[:end].mean())/scale
    base = f.loc[state.index]
    extended = base.join(base.mul(state, axis=0).add_prefix("scaled_"))
    later = f.index[f.index.get_loc(end)+1+release_gap:]
    later = later[y.loc[later].notna().all(axis=1)]
    if len(later) < 2:
        raise ValueError("Insufficient complete held-out months")
    summary, tables = {}, {}
    for label, design in (("linear", base), ("scaled", extended)):
        model = linear_sdf(r.loc[base.index], design, as_of=end, lags=lags)
        products = model.evaluate(y.loc[later], design.loc[later])
        summary[label] = dict(nobs=len(model.sdf), test_months=len(products),
                              test_euler_rms=float(np.sqrt(np.mean(products.mean()**2))),
                              train_j=model.fit.j_test, condition=model.fit.diagnostics,
                              params=model.fit.params.to_dict(), factor_means=model.factor_means.to_dict())
        tables[label+"_products"] = products
        tables[label+"_covariance"] = model.fit.covariance
    return EmpiricalStudy(summary, tables)


def us_pricing(sample: MonthlySample, *, design=DEFAULT, state_window=12, split="2000-12"):
    """US fixed-vintage reference. Keep portfolio replication evidence and empirical version separate."""
    if not all(sample.official.index.equals(t.index) for t in (sample.training, sample.test, sample.legs)):
        raise ValueError("Misaligned sample panels")
    audit, tables = replication(sample)
    rf = sample.official.RF
    r, y = [frame.sub(rf, axis=0) for frame in (sample.training, sample.test)]
    f = sample.official[["Mkt-RF"]].join(tables["replicated"])
    study = conditional_pricing(r, y, f, design=design, state_window=state_window)
    end = pd.Period(split, freq="M").to_timestamp("M").tz_localize("UTC")
    kernels = scaled_sdf(r, y, f, split=end, state_window=state_window, release_gap=design.release_gap)
    names = ["conditional.py", "empirical.py", "french.py", "moments.py", "../econometrics/gmm.py"]
    code = {name: sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names}
    study.summary.update(schema="us.pricing.v1", source=sample.source, replication=audit,
                         first_month=f.index[0].isoformat(), last_month=f.index[-1].isoformat(),
                         sdf_split=end.isoformat(), sdf=kernels.summary, units="monthly decimal return",
                         code_sha256=code, versions={p: version(p) for p in ("numpy", "pandas", "scipy")})
    study.tables.update(kernels.tables, **tables)
    return study


def price_recovery(*, runs=50, draws=99, seed=4602):
    """Pair measurement error and misspecification cases on the same primitive shocks."""
    if type(runs) is not int or runs < 1:
        raise ValueError("Need a positive number of recovery paths")
    rng = np.random.default_rng(seed)
    truth = np.array([.005, .003])
    dates = pd.date_range("2000-01-31", periods=240, freq=pd.offsets.MonthEnd(), tz="UTC")
    n = 16
    rows = []
    for i in range(runs):
        f = rng.normal(size=(len(dates), 2))*[.04, .025]+truth
        shock = rng.normal(size=(len(dates), n))
        x = pd.DataFrame(f, dates, ["market", "style"])
        style = np.linspace(-1., 1., n//2)
        for dispersion, noise, omitted in ((1., .01, 0.), (.15, .04, 0.), (.15, .04, .001)):
            beta = np.column_stack([np.ones(n), np.tile(style, 2)*dispersion])
            # A deterministic omitted premium is observationally confounded with style.
            y = f @ beta.T + noise*shock + omitted*np.tile(style, 2)
            r = pd.DataFrame(y, dates, [f"asset{k}" for k in range(n)])
            study = conditional_pricing(r.iloc[:, :n//2], r.iloc[:, n//2:], x,
                                        design=Design(draws=draws, block=12, seed=seed+i))
            price = study.summary["risk_prices"]["style"]
            rows.append(dict(path=i, dispersion=dispersion, noise=noise, omitted=omitted,
                             error=price["mean"]-truth[1], width=price["upper"]-price["lower"],
                             covered=price["lower"] <= truth[1] <= price["upper"],
                             condition=study.summary["max_cross_condition"]))
    return pd.DataFrame(rows)
