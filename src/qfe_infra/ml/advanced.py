"""Phase 21A. Matched rolling forecasts, local book inputs and daily account replay."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..allocation import top_k_weights
from ..comparison import reconcile
from ..comparison.study import replay_targets
from ..config import BacktestConfig
from ..econometrics import block_mean_interval
from ..experiments.archive import digest
from ..factors import FactorEngine
from ..microstructure.book import Entry, Message
from ..microstructure.flow import features
from ..research import chronological_split, forward_returns
from ..research.demo import demo
from .advanced_neural import gru_forecast, price_kernel, pricing_sample
from .archive import versions
from .models import ModelSpec, evaluate, fit_model


WINDOW = 4
EMBARGO = 1
REFIT = 18
SEED = 2103
PRICES = ("REV_1", "REV_5", "MOM_20")
BOOK = ("imbalance", "ofi")
ACCOUNT = dict(initial_capital=100_000., slippage_bps=5., commission_per_share=.013,
               minimum_commission=1.30, max_position_weight=.45)
ALLOCATION = dict(k=2, cash_reserve=.1)


def quote_streams(panel):
    """Synthetic negative control. Sizes are independent of the daily price innovations."""
    rng = np.random.default_rng(2102)
    streams = {}
    for symbol, opens in panel.history("open", as_of=panel.sessions[-1]).items():
        rows = []
        for day, price in opens.items():
            close = (day+pd.Timedelta(hours=21)).value
            mid = round(price*100)
            # Exchange time alone would incorrectly admit the third message at this close.
            for kind, before, delay in (("snapshot", 800, 2), ("quote", 120, 2), ("quote", 1, 6)):
                stamp = close-before*1_000_000
                entries = tuple(Entry(side, tick, int(rng.integers(10, 200)))
                                for side, tick in (("bid", mid-1), ("ask", mid+1)))
                rows.append(Message(len(rows)+1, stamp, stamp+delay*1_000_000, kind,
                                    entries=entries, instrument=symbol))
        streams[symbol] = tuple(rows)
    return streams


def _observations(stream, days, symbol):
    closes = days+pd.Timedelta(hours=21)
    it = features(stream, "L1", as_of=closes[-1].value, instrument=symbol)
    pending = next(it, None)
    for day, close in zip(days, closes, strict=True):
        last = None
        while pending is not None and pending.view.message.receive_ns <= close.value:
            last = pending
            pending = next(it, None)
        if (last is None or last.imbalance is None or last.ofi is None
                or last.view.message.receive_ns < close.value-1_000_000_000):
            raise ValueError(f"Missing fresh L1 observation for {symbol} on {day}")
        m = last.view.message
        yield dict(datetime=day, symbol=symbol, sequence=m.seq, exchange_ns=m.exchange_ns,
                   receive_ns=m.receive_ns, close_ns=close.value, imbalance=last.imbalance, ofi=last.ofi)


def windows(panel, streams, *, as_of):
    """Precompute strictly trailing windows on a balanced, complete panel."""
    days = panel.sessions[panel.sessions <= as_of]
    if not len(days) or days[-1] != as_of or set(streams) != set(panel.symbols):
        raise ValueError("Expected a session and one stream per symbol")
    grid = pd.MultiIndex.from_product([days, panel.symbols], names=["datetime", "symbol"])
    prices = FactorEngine(panel).compute(PRICES, as_of=as_of)
    if not prices.index.equals(grid):
        raise ValueError("Expected a complete, eligible panel")
    books = pd.DataFrame(row for symbol in panel.symbols
                         for row in _observations(streams[symbol], days, symbol))
    books = books.set_index(["datetime", "symbol"]).loc[grid]
    current = prices.join(books[list(BOOK)])
    grouped = current.groupby(level="symbol", sort=False)
    x = pd.concat([grouped.shift(lag).add_prefix(f"{lag}_") for lag in reversed(range(WINDOW))], axis=1)
    return x.dropna(), books


@dataclass(frozen=True)
class Trial:
    kind: str
    book: bool = False
    trees: int = 0
    depth: int = 0

    @property
    def family(self):
        return self.kind + ("_book" if self.book else "_price")


TRIALS = (Trial("ridge"),
          *(Trial("boosting", book, trees, depth) for book in (False, True)
            for trees in (16, 32) for depth in (1, 2)),
          Trial("gru"), Trial("gru", True))


def _predict(trial, x, y, test):
    if not trial.book:
        columns = [c for c in x if not c.endswith(BOOK)]
        x, test = x[columns], test[columns]
    if trial.kind == "gru":
        prediction = gru_forecast(x, y, test, window=WINDOW, seed=SEED)
    else:
        spec = ModelSpec(trial.kind, seed=SEED, trees=trial.trees, depth=trial.depth)
        prediction = fit_model(spec, x, y, horizon=1).predict(test)
    if not prediction.index.equals(test.index) or not np.isfinite(prediction).all():
        raise ValueError("Invalid forecasts")
    return prediction


def _mature(panel, x, cutoff):
    eligible = forward_returns(panel, [1], as_of=cutoff)[1].dropna()
    train = x.loc[x.index.isin(eligible.index)]
    if train.empty:
        raise ValueError("No mature training labels")
    return train, eligible.loc[train.index]


def select(panel, streams, *, train_end, validation_end, trials=TRIALS):
    """Select one configuration per family, using only the training and validation prefix."""
    days = panel.sessions
    split = chronological_split(days, train_end=train_end, validation_end=validation_end,
                                horizon=1, embargo=EMBARGO)
    x, _ = windows(panel, streams, as_of=validation_end)
    train, target = _mature(panel, x, train_end)
    valid = x.loc[x.index.get_level_values(0).isin(days[split == "validation"])]
    actual = forward_returns(panel, [1], as_of=validation_end)[1].loc[valid.index]
    if valid.empty or actual.isna().any() or not trials or len(set(trials)) != len(trials):
        raise ValueError("Expected a complete validation sample and distinct trials")
    rows, timings, winners = [], [], {}
    for i, trial in enumerate(trials):
        start = perf_counter()
        record = dict(**asdict(trial), family=trial.family, n_train=len(train), n_valid=len(valid),
                      status="succeeded", failure="", validation_mse=None)
        try:
            prediction = _predict(trial, train, target, valid)
            mse = (prediction-actual).pow(2).mean()
            if not np.isfinite(mse):
                raise FloatingPointError("Nonfinite loss")
            record["validation_mse"] = mse
            winners[trial.family] = min((mse, i), winners.get(trial.family, (np.inf, i)))
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            record.update(status="failed", failure=type(exc).__name__)
        rows.append(record)
        timings.append(perf_counter()-start)
    table = pd.DataFrame(rows).rename_axis("trial")
    table["selected"] = table.index.isin([i for _, i in winners.values()])
    selected = tuple(trials[i] for _, i in winners.values())
    return selected, table, timings


def forecast(panel, streams, frozen, *, validation_end):
    """Expanding fits. The last two unlabeled sessions still receive forecasts."""
    x, books = windows(panel, streams, as_of=panel.sessions[-1])
    days = panel.sessions
    start = days.get_loc(validation_end)+EMBARGO+1
    rows, predictions, timings = [], [], []
    for i in range(start, len(days), REFIT):
        block = days[i:i+REFIT]
        cutoff = days[i-EMBARGO-1]
        train, y = _mature(panel, x, cutoff)
        last_train = train.index.get_level_values(0).max()
        maturity = days[days.get_loc(last_train)+2]
        if maturity > cutoff:
            raise ValueError("Immature training sample")
        test = x.loc[pd.MultiIndex.from_product([block, panel.symbols])]
        now = perf_counter()
        frame = pd.DataFrame({trial.family: _predict(trial, train, y, test) for trial in frozen})
        timings.append(perf_counter()-now)
        predictions.append(frame)
        rows.append(dict(train_end=last_train, maturity=maturity, cutoff=cutoff, n_train=len(y),
                         first=block[0], last=block[-1], n_prediction=len(test)))
    return pd.concat(predictions), pd.DataFrame(rows).rename_axis("fold"), books, timings


def _accounts(root, panel, predictions):
    days = predictions.index.get_level_values("datetime").unique()
    config = BacktestConfig(root, panel.symbols, sessions=panel.sessions, alignment="union",
                            start_date=days[0], end_date=days[-1], **ACCOUNT)
    actual = forward_returns(panel, [1])[1].loc[predictions.index]
    performance, targets, ledgers, fills, orders = {}, {}, {}, {}, {}
    for name, values in predictions.items():
        weights = top_k_weights(values, **ALLOCATION, max_weight=config.max_position_weight)
        run = replay_targets(config, weights, "daily")
        audit = reconcile(run, panel)
        if not audit.index.equals(days):
            raise ValueError("Mismatched evaluation calendars")
        performance[name] = dict(**evaluate(values, actual), commission=audit.fees.sum(),
                                 slippage=run.rebalances.slippage.sum(), turnover=run.rebalances.filled_turnover.sum(),
                                 net_return=audit.total.iloc[-1]/config.initial_capital-1, fills=len(run.fills),
                                 rejected=run.orders.status.eq("REJECTED").sum(),
                                 cancelled=run.orders.status.eq("CANCELLED").sum(),
                                 max_nav_error=audit.equity_error.abs().max())
        targets[name], ledgers[name], fills[name] = weights, audit, run.fills
        orders[name] = run.orders
    daily = predictions.sub(actual, axis=0).pow(2).groupby(level="datetime").mean().dropna()
    gaps = []
    for name in daily:
        for baseline in ("ridge_price", name.replace("_book", "_price")):
            if baseline != name:
                interval = block_mean_interval(daily[name]-daily[baseline], block=5, seed=2106)
                gaps.append(dict(model=name, baseline=baseline, **interval))
    return dict(metrics=pd.DataFrame(performance).T.rename_axis("model"),
                predictions=predictions.assign(realized=actual), weights=pd.DataFrame(targets),
                accounts=pd.concat(ledgers, names=["model", "datetime"]),
                mse_gaps=pd.DataFrame(gaps).set_index(["model", "baseline"]),
                orders=pd.concat(orders, names=["model", "row"]),
                fills=pd.concat(fills, names=["model", "row"]))


def advanced_study():
    """One predeclared synthetic forecast evaluation and an independent pricing experiment."""
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        panel = demo(Path(tmp), seed=2101, periods=180, count=6)
        streams = quote_streams(panel)
        train_end, validation_end = panel.sessions[[107, 143]]
        protocol = dict(trials=[asdict(t) for t in TRIALS], window=WINDOW, embargo=EMBARGO, refit=REFIT,
                        horizon=1, train_end=train_end.isoformat(), validation_end=validation_end.isoformat(),
                        data_seed=2101, book_seed=2102, fit_seed=SEED, prices=PRICES, book=BOOK)
        selected, trials, costs = select(panel, streams, train_end=train_end, validation_end=validation_end)
        if {s.family for s in selected} != {t.family for t in TRIALS}:
            raise RuntimeError("No successful candidate for at least one model family")
        freeze = dict(protocol=protocol, selected=[asdict(s) for s in selected],
                      policy=dict(**ALLOCATION, **ACCOUNT, frequency="daily"),
                      trials_sha256=sha256(trials.to_csv().encode()).hexdigest())
        fingerprint = digest(freeze)
        forecast_table, folds, observations, times = forecast(panel, streams, selected, validation_end=validation_end)
        tables = _accounts(tmp, panel, forecast_table)
        returns, factors, spec = pricing_sample()
        start = perf_counter()
        pricing, diagnostics = price_kernel(returns, factors, **spec)
        pricing["data_seed"] = 2104
        elapsed = perf_counter()-start
    libraries = {name: version(name) for name in ("torch", "arch", "linearmodels", "statsmodels", "threadpoolctl")}
    summary = dict(kind="synthetic", versions=dict(**versions(), **libraries),
                   sources=panel.metadata["sources"], frozen_sha256=fingerprint, **freeze,
                   implementation={f.name: sha256(f.read_bytes()).hexdigest()
                                   for f in Path(__file__).parent.glob("advanced*.py")},
                   book_sha256=sha256(observations.to_csv().encode()).hexdigest(),
                   failures=int(trials.status.eq("failed").sum()), pricing=pricing,
                   seconds=dict(validation_by_trial=costs, refit_by_fold=times, pricing=elapsed))
    return summary, dict(trials=trials, folds=folds, book=observations, **tables,
                         **{"pricing_"+key: value for key, value in diagnostics.items()})
