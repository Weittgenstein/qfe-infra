"""CE23 and CE25A. Rebuild historical US inputs offline, keeping local and release clocks separate."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.macro import fred, vintage
from ..datasets.models import instant
from ..econometrics import block_mean_interval
from . import reference, reference_gdp
from .structural import require
from .study import END, TARGET, UNITS


PINS = {TARGET: "e9ba4403a270e74b088ca4c739440598da82c705195db94e6026f37d3486cd61",
        "PCEC96": "019ab074d2d5b2ae6394fa155987fd8c3ef21804b7c9aedb3376faaafaa604f1",
        "FEDFUNDS": "fc7fffb07c2e15c89afa0b39520c998bb7fec09f16dc2613a5996d59af21bf31",
        "PCEPI": "49976eb67be45e43489665a7bb10285c6d0dc0d49ca4337109c11f6e4884cd20"}


def _series(directory, series, unit, cutoff):
    matches = []
    for path in Path(directory).glob("fred-*/manifest.json"):
        meta = json.loads(path.read_bytes())
        if meta["params"]["series_id"] == series and meta["sha256"] == PINS[series]:
            matches.append((path.parent, meta))
    require(len(matches) == 1, f"Expected one pinned {series} archive")
    path, meta = matches[0]
    require(instant(meta["ingested_at"]) <= cutoff, f"{series} not yet received")
    data = fred(path, unit)
    require(data and all(row.series == series and row.source == "FRED:"+PINS[series] for row in data),
            "Wrong vintage source")
    return data, dict(sha256=PINS[series], ingested_at=meta["ingested_at"], unit=unit)


def historical_rate(root, *, as_of):
    """An ex post sensitivity input. Monthly reinvestment at the previous month's rate."""
    sources = {}
    levels = {}
    for series, unit in (("FEDFUNDS", "annual percent"), ("PCEPI", "index")):
        rows, sources[series] = _series(Path(root)/"expansion/macro_sec", series, unit, instant(as_of))
        levels[series] = {pd.Period(k[1], freq="M"): row.value for k, row in vintage(rows, END).items()}
    dates = pd.period_range("2010-12", "2024-12", freq="M")
    x = pd.DataFrame(levels).reindex(dates)
    require(np.isfinite(x).all().all() and (x.PCEPI > 0).all() and (x.FEDFUNDS > -1200).all(),
            "Incomplete historical rate path")
    gross = (1+x.FEDFUNDS.shift(1)/1200)/(x.PCEPI/x.PCEPI.shift(1))
    rate = np.expm1(12*np.log(gross.iloc[1:]).mean())
    check = (np.prod(1+x.FEDFUNDS.to_numpy()[:-1]/1200)*x.PCEPI.iloc[0]/x.PCEPI.iloc[-1])**(1/14)-1
    require(abs(rate-check) < 1e-12, "Real return compounding mismatch")
    return dict(rate=float(rate), sources=sources, first="2011-01", last="2024-12", vintage=END)


def evaluate_rbc(solution, rows, *, window, train_through, cutoff):
    """Fixed posterior and AR coefficients. Refilter both forecasts on each first release."""
    history = reference_gdp._history(rows, cutoff, window)
    last_train = pd.Period(train_through, freq="Q")
    require(last_train in history.index and str(history.index[-1]) == window[1], "Incomplete evaluation sample")
    train = history.loc[:last_train]
    n = len(train)
    require(n >= 12 and len(history) >= n+5, "Need 12 training observations and five evaluation releases")
    fit = reference_gdp.estimate(solution, rows, as_of=train.known.iloc[-1], window=window)
    x = train.value.to_numpy()
    design = np.column_stack((np.ones(n-1), x[:-1]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, x[1:], rcond=None)
    require(rank == 2, "AR benchmark unidentified")
    forecasts = []
    for i in range(n, len(history)):
        origin = history.iloc[i-1]
        actual = history.iloc[i]
        f = reference_gdp.forecast(fit, rows, as_of=origin.known)
        require(f["target"] == str(actual.name) and origin.known < actual.known, "Mismatched target clock")
        forecasts.append(dict(target=f["target"], origin=f["as_of"], known=actual.known.isoformat(),
                              outcome=actual.value, mean=f["mean"], p05=f["p05"], p95=f["p95"],
                              ar=float(coefficients @ [1., origin.value])))
    table = pd.DataFrame(forecasts, index=history.index[n:])
    loss = (table["mean"]-table.outcome).abs()
    benchmark = (table.ar-table.outcome).abs()
    paired = block_mean_interval(loss-benchmark, block=4, seed=2501)
    return fit, dict(n=len(table), first=forecasts[0]["target"], last=forecasts[-1]["target"],
                     mae=float(loss.mean()), ar_mae=float(benchmark.mean()), paired=paired,
                     coverage=float(table.outcome.between(table.p05, table.p95).mean()), forecasts=forecasts)


def us_rbc(root, *, as_of, **runtime):
    rows, source = _series(Path(root)/"economic", TARGET, UNITS[TARGET], instant(as_of))
    model = reference.solve("rbc", **runtime)
    # Earlier quarters arrived in one batch in this particular archive.
    fit, validation = evaluate_rbc(model, rows, window=("2014Q3", "2024Q4"),
                                   train_through="2019Q4", cutoff=END)
    return dict(parameters=fit.diagnostics["posteriors"], covariance=fit.diagnostics["covariance"],
                diagnostics=fit.diagnostics["identification"], sources={TARGET: source}, validation=validation,
                fit=fit._payload() | {"digest": fit.digest}, available_at=source["ingested_at"])
