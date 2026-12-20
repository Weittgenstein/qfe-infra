"""Replay a monthly dynamic factor and a quarterly bridge at information arrivals."""
from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd

from ..datasets.macro import vintage
from ..fundamentals.statements import _instant


@dataclass
class Nowcast:
    changes: pd.DataFrame
    forecasts: pd.DataFrame
    scores: pd.DataFrame
    training: pd.DataFrame


def filter_factor(standardized, *, persistence=.6):
    """Scalar stationary AR(1), unit loadings and independent unit measurement noise."""
    if (not isinstance(standardized, pd.DataFrame) or standardized.empty
            or not standardized.columns.is_unique or not isinstance(standardized.index, pd.PeriodIndex)
            or not standardized.index.equals(pd.period_range(standardized.index[0],
                                                              periods=len(standardized), freq="M"))
            or not -1 < persistence < 1):
        raise ValueError("Expected consecutive months, distinct indicators and stationary dynamics")
    x = standardized.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(x).any():
        raise ValueError("Infinite measurement")
    mean, variance = 0., 1.
    states = []
    for measurements in x:
        prior = persistence * mean
        prior_var = persistence**2 * variance + (1 - persistence**2)
        observed = measurements[~np.isnan(measurements)]
        variance = 1 / (1 / prior_var + len(observed))
        mean = variance * (prior / prior_var + observed.sum())
        states.append((mean, variance, len(observed)))
    return pd.DataFrame(states, index=standardized.index, columns=["factor", "variance", "observed"])


def _bridge(snapshot, monthly, labels, quarter, persistence, min_train):
    # Re-estimate historical features on this vintage. No interpolation across missing months.
    end = quarter.asfreq("M")
    levels = {name: {} for name in monthly}
    for (name, period), row in snapshot.items():
        if name in levels and period <= end.start_time.date():
            levels[name][period] = row.value
    frame = pd.DataFrame(levels, dtype=float)
    if frame.empty:
        return
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    frame = frame.reindex(pd.period_range(frame.index.min(), end, freq="M"))
    growth = np.log(frame).diff()
    history = growth.loc[growth.index < end - 2]
    scale = history.std()
    if scale.isna().any() or (scale <= 0).any():
        return
    state = filter_factor((growth - history.mean()) / scale, persistence=persistence)
    grouped = state.groupby(state.index.asfreq("Q"))
    signal = grouped.factor.mean()
    complete = (state.observed > 0).groupby(state.index.asfreq("Q")).sum() == 3
    train = [q for q in sorted(labels) if q < quarter and complete.get(q, False)]
    if len(train) < min_train:
        return
    y = np.array([labels[q].value for q in train])
    design = np.column_stack([np.ones(len(train)), signal.loc[train]])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 2:
        raise ValueError("Rank-deficient quarterly bridge")
    last = state.loc[state.observed > 0].iloc[-1]
    probability = .5 * erfc(last.factor / sqrt(2 * last.variance))
    fit = dict(
        n_train=len(train), train_through=train[-1],
        last_label_at=max(labels[q].known for q in train),
        state_month=last.name, filtered=last.factor, variance=last.variance,
        prob_below_mean=probability, regime="weak" if probability > .5 else "strong",
        measurements=int(state.observed.loc[end-2:end].sum()),
        signal=signal[quarter], intercept=beta[0], loading=beta[1],
        forecast=beta[0] + beta[1] * signal[quarter], baseline=y.mean())
    sample = [dict(train_quarter=q, signal=signal[q], value=labels[q].value,
                   known=labels[q].known, revision=labels[q].revision, source=labels[q].source)
              for q in train]
    return fit, sample


def _timeline(rows, monthly, target, cutoff):
    units = {}
    events = set()
    for row in rows:
        if row.series not in (*monthly, target):
            raise ValueError("Undeclared series")
        if units.setdefault(row.series, row.unit) != row.unit:
            raise ValueError("Inconsistent series units")
        period = pd.Period(row.period, freq="Q" if row.series == target else "M")
        if row.period != period.start_time.date() or row.known.date() <= period.end_time.date():
            raise ValueError("Expected period start and availability after period end")
        if row.series in monthly and row.value is not None and row.value <= 0:
            raise ValueError("Expected positive indicator levels")
        events.add(row.known)
        if row.valid_until is not None and row.valid_until <= cutoff:
            events.add(row.valid_until)
    return sorted(events)


def _changes(before, after, stamp):
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        if old is new:
            continue
        row = new or old
        yield dict(as_of=stamp, series=row.series, period=row.period, unit=row.unit,
                   action="expired" if not new else ("revision" if old else "added"),
                   previous_revision=old.revision if old else None,
                   previous_value=old.value if old else None, value=new.value if new else None,
                   revision=row.revision, release=row.release, available=row.available,
                   source=row.source)


def _lock_targets(labels, snapshot, target, first, last):
    """The first visible numeric publication survives later revisions and expirations."""
    for (name, period), row in snapshot.items():
        if name == target and row.value is not None:
            q = pd.Period(period, freq="Q")
            if first <= q <= last:
                labels.setdefault(q, row)


def replay_nowcast(rows, *, monthly, target, first_quarter, last_quarter, as_of,
                   min_train=12, persistence=.6):
    """Predict the next unreported quarter. Declare a window with original target coverage."""
    cutoff = _instant(as_of)
    first, last = (pd.Period(q, freq="Q") for q in (first_quarter, last_quarter))
    if (isinstance(monthly, str) or len(set(monthly)) != len(monthly) or not monthly
            or target in monthly or first > last or pd.isna(first) or pd.isna(last)
            or type(min_train) is not int or min_train < 3 or not -1 < persistence < 1):
        raise ValueError("Invalid bridge specification")
    rows = [r for r in rows if r.known <= cutoff]
    before, labels = {}, {}
    changes, forecasts, training = [], [], []
    for stamp in _timeline(rows, monthly, target, cutoff):
        snapshot = vintage(rows, stamp)
        batch = list(_changes(before, snapshot, stamp))
        before = snapshot
        if not batch:
            continue
        changes.extend(batch)
        _lock_targets(labels, snapshot, target, first, last)
        if len(labels) < min_train:
            continue
        quarter = max(labels) + 1
        if quarter > last or stamp.date() < quarter.start_time.date():
            continue
        bridge = _bridge(snapshot, monthly, labels, quarter, persistence, min_train)
        if bridge is None:
            continue
        result, sample = bridge
        training.extend(dict(as_of=stamp, quarter=quarter, **row) for row in sample)
        previous = forecasts[-1] if forecasts and forecasts[-1]["quarter"] == quarter else None
        delta = result["forecast"] - previous["forecast"] if previous else np.nan
        forecasts.append(dict(as_of=stamp, quarter=quarter, changes=len(batch), delta=delta, **result))

    # Keep outcome vintage, release clock and realized errors outside all feature rows.
    scores = []
    for item in forecasts:
        row = labels.get(item["quarter"])
        if row is not None:
            if row.known <= item["as_of"]:
                raise ValueError("Target already visible at forecast time")
            scores.append(dict(as_of=item["as_of"], quarter=item["quarter"],
                               target=target, unit=row.unit, revision=row.revision,
                               known=row.known, source=row.source, actual=row.value,
                               forecast=item["forecast"], baseline=item["baseline"],
                               error=item["forecast"] - row.value,
                               baseline_error=item["baseline"] - row.value))
    audit = pd.DataFrame(changes)
    if not audit.empty:
        audit = audit.astype({"previous_revision": "string", "previous_value": float, "value": float})
        audit["release"] = pd.to_datetime(audit.release, utc=True)
    return Nowcast(audit, pd.DataFrame(forecasts), pd.DataFrame(scores), pd.DataFrame(training))
