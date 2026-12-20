"""Rolling cross-sectional prices on training portfolios, scored on distinct test assets."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .._reports import save_tables
from ..universe.membership import session_label
from .french import LEGS, MonthlySample, replication
from .two_pass import _solve, fama_macbeth


@dataclass(frozen=True)
class Design:
    beta_window: int = 60
    price_window: int = 60
    release_gap: int = 1
    block: int = 12
    draws: int = 2000
    seed: int = 2401

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < (0 if name in ("release_gap", "seed") else 1):
                raise ValueError(f"Invalid {name}")
        if self.draws < 2:
            raise ValueError("Need at least two bootstrap draws")


@dataclass
class EmpiricalStudy:
    summary: dict
    tables: dict[str, pd.DataFrame]


def _panels(training, test, factors, as_of):
    frames = []
    for frame in (training, test, factors):
        if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique
                or any(not isinstance(c, str) or not c for c in frame)
                or not isinstance(frame.index, pd.DatetimeIndex) or str(frame.index.tz) != "UTC"
                or not frame.index.is_unique or not frame.index.is_monotonic_increasing):
            raise ValueError("Expected ordered UTC monthly panels with unique named columns")
        if as_of is not None:
            end = session_label(as_of)
            if end not in frame.index:
                raise ValueError("Cutoff must be a recorded month end")
            frame = frame.loc[:end]
        months = pd.date_range(frame.index[0], periods=len(frame), freq=pd.offsets.MonthEnd())
        if (not frame.index.equals(months.normalize()) or frames and not frames[0].index.equals(months)
                or any(dtype.kind not in "iuf" for dtype in frame.dtypes)):
            raise ValueError("Expected aligned numeric panels on complete calendar month ends")
        frames.append(frame.astype(float))
    if len(set(training) | set(test) | set(factors)) != sum(f.shape[1] for f in frames):
        raise ValueError("Training assets, test assets and factors must be distinct")
    if np.isinf(frames[1].to_numpy()).any():
        raise ValueError("Infinite test return")
    return frames


def _predict(training, held, factors, design, targets, calendar):
    # No coefficient ending after the final observable date enters even a diagnostic.
    stop = len(training)-1-design.release_gap
    fit = fama_macbeth(training.iloc[:stop], factors.iloc[:stop], window=design.beta_window,
                       intercept=False, lags=design.block-1)
    trailing = fit.risk_prices.rolling(design.price_window).mean().iloc[design.price_window-1:]
    if not trailing.index.equals(pd.DatetimeIndex(calendar.latest_input)):
        raise ValueError("Risk-price clock mismatch")
    prices = trailing.set_axis(calendar.index)
    x = np.column_stack([np.ones(len(factors)), factors.to_numpy()])
    y = held.to_numpy()
    betas = np.full((len(targets), held.shape[1], factors.shape[1]), np.nan)
    for i, target in enumerate(targets):
        stop = target-design.release_gap
        window = slice(stop-design.beta_window, stop)
        # Keep the full calendar. Never bridge a hole with an older observation.
        complete = np.isfinite(y[window]).all(axis=0)
        if complete.any():
            coef, _ = _solve(x[window], y[window][:, complete], calendar.index[i])
            betas[i, complete] = coef[1:].T
    predicted = np.einsum("tnk,tk->tn", betas, prices.to_numpy())
    index = pd.MultiIndex.from_product([prices.index, held.columns], names=["target", "asset"])
    beta_table = pd.DataFrame(betas.reshape(len(index), -1), index=index, columns=factors.columns)
    diagnostics = fit.diagnostics.join(fit.risk_prices)
    return predicted, dict(first_pass=beta_table, forecast_prices=prices,
                           cross_sections=diagnostics, inference=fit.inference)


def _intervals(base, extended, keep, design):
    """Paired circular blocks on the original monthly axis, including unscored months."""
    n = len(keep)
    rng = np.random.default_rng(design.seed)
    weights = np.zeros((design.draws, n))
    offsets = np.arange(design.block)
    for i in range(design.draws):
        starts = rng.integers(n, size=(n+design.block-1)//design.block)
        idx = (starts[:, None]+offsets).ravel()[:n] % n
        weights[i] = np.bincount(idx, minlength=n)
    weights = weights[:, keep]
    weights = weights[weights.sum(axis=1) > 0]
    if len(weights) < 2:
        raise ValueError("Insufficient nonempty bootstrap draws")
    weights /= weights.sum(axis=1, keepdims=True)

    def metrics(errors):
        matched = errors[keep]
        means = weights @ matched
        return {
            "rms_pricing_error": (np.sqrt(np.mean(matched.mean(axis=0)**2)),
                                  np.sqrt(np.mean(means**2, axis=1))),
            "return_rmse": (np.sqrt(np.mean(matched**2)),
                            np.sqrt(weights @ np.mean(matched**2, axis=1))),
        }

    first, second = metrics(base), metrics(extended)
    summary = {}
    for name, (a, draws) in first.items():
        b, other = second[name]
        low, high = np.quantile(other-draws, [.025, .975])
        summary[name] = dict(baseline=float(a), extended=float(b), change=float(b-a),
                             lower=float(low), upper=float(high))
    return dict(**summary, nonempty_draws=len(weights))


def paired_pricing(training_excess, test_excess, factors, *, baseline=("Mkt-RF",),
                   design=Design(), as_of=None) -> EmpiricalStudy:
    """Forecast only from a mature prefix. Never estimate risk prices on the held-out assets."""
    train, held, full = _panels(training_excess, test_excess, factors, as_of)
    if (not isinstance(baseline, (tuple, list)) or not baseline or len(baseline) != len(set(baseline))
            or not set(baseline) < set(full)):
        raise ValueError("Expected a nonempty strict subset of factors")
    n = len(train)
    first = design.beta_window+design.price_window+design.release_gap
    if n-first <= design.block:
        raise ValueError("Insufficient months after rolling windows and publication gap")
    targets = np.arange(first, n)
    end = targets-1-design.release_gap
    dates = train.index
    calendar = pd.DataFrame(dict(
        formation=dates[targets-1], latest_input=dates[end],
        beta_start=dates[end-design.beta_window+1], price_start=dates[end-design.price_window+1],
    ), index=dates[targets].rename("target"))
    base, base_tables = _predict(train, held, full[list(baseline)], design, targets, calendar)
    extended, extended_tables = _predict(train, held, full, design, targets, calendar)
    actual = held.to_numpy()[targets]
    forecastable = np.isfinite(base)
    if not np.array_equal(forecastable, np.isfinite(extended)):
        raise ValueError("Inconsistent forecast coverage")
    available = np.isfinite(actual)
    keep = (forecastable & available).all(axis=1)
    if keep.sum() <= design.block:
        raise ValueError("Insufficient matched evaluation months")
    calendar["ready"] = forecastable.sum(axis=1)
    calendar["observed"] = available.sum(axis=1)
    calendar["paired"] = (forecastable & available).sum(axis=1)
    calendar["scored"] = keep
    calendar["reason"] = np.select(
        [~forecastable.all(axis=1), ~available.all(axis=1)], ["incomplete_beta", "missing_target"],
        default="matched")
    predictions = pd.DataFrame(dict(
        actual=actual.ravel(), baseline=base.ravel(), extended=extended.ravel(),
        scored=np.repeat(keep, held.shape[1]),
    ), index=base_tables["first_pass"].index)
    errors = pd.DataFrame(dict(baseline=(actual-base)[keep].mean(axis=0),
                               extended=(actual-extended)[keep].mean(axis=0)), index=held.columns)
    summary = dict(
        design=asdict(design), first_month=dates[0].date().isoformat(),
        last_month=dates[-1].date().isoformat(), first_target=calendar.index[0].date().isoformat(),
        first_scored=calendar.index[keep][0].date().isoformat(),
        training_assets=list(train), test_assets=list(held), baseline=list(baseline), extended=list(full),
        primary="rms_pricing_error", direction="extended_minus_baseline", confidence=.95,
        mean_forecast_prices=extended_tables["forecast_prices"].loc[keep].mean().to_dict(),
        attrition=dict(
            months=n, warmup=first, missing_test_returns=int(held.isna().sum().sum()),
            candidate_months=len(keep), candidate_rows=actual.size,
            incomplete_beta_rows=int((~forecastable).sum()),
            missing_target_after_beta=int((forecastable & ~available).sum()),
            lost_to_common_dates=int((forecastable & available)[~keep].sum()),
            matched_months=int(keep.sum()), matched_rows=int(keep.sum())*held.shape[1]),
        **_intervals(actual-base, actual-extended, keep, design),
    )
    tables = dict(calendar=calendar, forecasts=predictions, pricing_errors=errors)
    for label, bundle in (("base", base_tables), ("extended", extended_tables)):
        tables.update({f"{label}_{name}": table for name, table in bundle.items()})
    return EmpiricalStudy(summary, tables)


def run_empirical(sample: MonthlySample, *, design=Design()) -> EmpiricalStudy:
    """Replicate declared references before comparing market and three-factor specifications."""
    if not all(sample.official.index.equals(x.index)
               for x in (sample.legs, sample.training, sample.test)):
        raise ValueError("Misaligned monthly panels")
    audit, tables = replication(sample)
    cash = sample.official["RF"]
    if not np.isfinite(cash.to_numpy()).all() or not np.isfinite(sample.official["Mkt-RF"]).all():
        raise ValueError("Missing RF or market return")
    factors = sample.official[["Mkt-RF"]].join(tables["replicated"])
    result = paired_pricing(sample.training.sub(cash, axis=0), sample.test.sub(cash, axis=0),
                            factors, design=design)
    packages = ["numpy", "pandas", "scipy", "statsmodels"]
    if sample.daily_legs is not None:
        packages.append("exchange-calendars")
    modules = ["empirical.py", "french.py", "two_pass.py"]
    code = {p: sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in modules}
    result.summary.update(source=sample.source, replication=audit, module_sha256=code,
                          versions={p: version(p) for p in packages})
    result.tables.update(tables)
    return result


def synthetic(seed=2400, periods=301) -> MonthlySample:
    """A periodic, exactly priced cross-section. Any complete 60-month factor mean is known."""
    rng = np.random.default_rng(seed)
    t = np.arange(periods)*2*np.pi/12
    dates = pd.date_range("2000-01-31", periods=periods, freq=pd.offsets.MonthEnd(), tz="UTC")
    truth = {"Mkt-RF": .005, "SMB": .002, "HML": .003}
    factors = np.column_stack([.025*np.cos(t), .015*np.sin(t), .02*np.cos(2*t)])+list(truth.values())
    rf = .001+.0002*np.sin(3*t)
    official = pd.DataFrame(factors, index=dates, columns=list(truth)).assign(RF=rf)
    market, size, value = factors.T
    small, large = rf+market+size/2, rf+market-size/2
    legs = pd.DataFrame(np.column_stack([small-value/2, small, small+value/2,
                                         large-value/2, large, large+value/2]),
                        index=dates, columns=LEGS)
    beta = rng.uniform([-0.1, -1.5, -1.5], [1.9, 1.5, 1.5], size=(74, 3))
    total = pd.DataFrame(factors @ beta.T+rf[:, None], index=dates,
                         columns=[f"P{j:02d}" for j in range(len(beta))])
    training = total.iloc[:, :25]
    annual_dates = dates+pd.offsets.YearEnd(0)
    annual = np.expm1(np.log1p(training).groupby(annual_dates).sum())
    annual = annual.loc[training.groupby(annual_dates).size().eq(12)]
    return MonthlySample(training, total.iloc[:, 25:], legs, official, annual,
                         dict(kind="synthetic", seed=seed, truth=truth,
                              sha256=sha256(total.to_csv().encode()).hexdigest()))


def save_empirical(study: EmpiricalStudy, root):
    return save_tables(root, study.summary, study.tables)
