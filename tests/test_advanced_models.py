from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("arch")
pytest.importorskip("linearmodels")
torch = pytest.importorskip("torch")
from threadpoolctl import threadpool_limits

from qfe_infra.experiments.archive import digest
from qfe_infra.ml import advanced as study
from qfe_infra.ml.advanced_neural import price_kernel, pricing_sample
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    panel = demo(tmp_path_factory.mktemp("prices"), seed=2101, periods=180, count=6)
    return panel, study.quote_streams(panel)


@pytest.fixture(scope="module")
def result():
    before = torch.random.get_rng_state()
    run = study.advanced_study()
    assert torch.equal(before, torch.random.get_rng_state())
    return run


def test_book_close_is_receive_bounded_and_lags_are_local(source):
    panel, streams = source
    days, symbol = panel.sessions, panel.symbols[0]
    x, book = study.windows(panel, streams, as_of=days[-1])
    prefix, old = study.windows(panel, streams, as_of=days[59])
    pd.testing.assert_frame_equal(x.loc[:days[59]], prefix)
    pd.testing.assert_frame_equal(book.loc[:days[59]], old)
    assert (book.receive_ns <= book.close_ns).all()
    assert (book.sequence % 3 == 2).all()
    for lag in range(study.WINDOW):
        snap, quote, late = streams[symbol][3*(59-lag):3*(60-lag)]
        assert late.exchange_ns < book.loc[(days[59-lag], symbol), "close_ns"] < late.receive_ns
        bid, ask = [e.qty for e in quote.entries]
        assert x.loc[(days[59], symbol), f"{lag}_imbalance"] == pytest.approx((bid-ask)/(bid+ask))
        ofi = bid-snap.entries[0].qty-ask+snap.entries[1].qty
        assert x.loc[(days[59], symbol), f"{lag}_ofi"] == ofi


def test_late_quote_does_not_supply_a_missing_close(source):
    panel, streams = source
    symbol = panel.symbols[0]
    events = list(streams[symbol])
    events[1] = replace(events[1], receive_ns=events[2].receive_ns)
    with pytest.raises(ValueError, match="fresh L1"):
        study.windows(panel, {**streams, symbol: events}, as_of=panel.sessions[29])


def test_failure_recorded_and_test_stream_not_needed_for_tuning(source):
    panel, streams = source
    a, b = panel.sessions[[107, 143]]
    prefix = {s: messages[:144*3] for s, messages in streams.items()}
    choices = (study.Trial("boosting", False, 0, 1), study.Trial("boosting", False, 16, 1))
    winners, records, times = study.select(panel, prefix, train_end=a, validation_end=b, trials=choices)
    assert records.status.tolist() == ["failed", "succeeded"]
    assert winners == (choices[1],) and records.failure.iloc[0]
    assert len(times) == 2
    with pytest.raises(ValueError, match="distinct"):
        study.select(panel, prefix, train_end=a, validation_end=b, trials=choices*2)


def test_frozen_trials_and_rolling_maturity(result, source):
    meta, tables = result
    panel, _ = source
    trials, folds, forecasts = (tables[k] for k in ("trials", "folds", "predictions"))
    assert len(trials) == 11 and meta["failures"] == 0
    assert meta["trials_sha256"] == sha256(trials.to_csv().encode()).hexdigest()
    assert meta["frozen_sha256"] == digest({k: meta[k] for k in ("protocol", "selected", "policy", "trials_sha256")})
    for family, block in trials.groupby("family"):
        assert block.index[block.selected].tolist() == [block.validation_mse.idxmin()]
        assert family in forecasts
    assert trials.n_train.eq(498).all() and trials.n_valid.eq(198).all()
    assert folds.n_train.tolist() == [714, 822]
    days = panel.sessions
    for f in folds.itertuples():
        assert days.get_loc(f.maturity) == days.get_loc(f.train_end) + 2
        assert f.maturity == f.cutoff
        assert days.get_loc(f.first) == days.get_loc(f.cutoff) + 2
    assert forecasts.realized.isna().sum() == 12
    assert len(forecasts) == 210 and forecasts.iloc[:, :-1].notna().all().all()


def test_each_ridge_refit_against_normal_equations(result, source):
    panel, streams = source
    _, tables = result
    x, _ = study.windows(panel, streams, as_of=panel.sessions[-1])
    x = x[[k for k in x if k.endswith(study.PRICES)]]
    opening = panel.history("open", as_of=panel.sessions[-1])
    actual = (opening.shift(-2)/opening.shift(-1)-1).stack()
    for f in tables["folds"].itertuples():
        train, test = x.loc[:f.train_end], x.loc[f.first:f.last]
        target = actual.loc[train.index].to_numpy()
        normalized = (train-train.mean())/train.std(ddof=0)
        a = normalized.to_numpy()
        beta = np.linalg.solve(a.T @ a+np.eye(a.shape[1]), a.T @ (target-target.mean()))
        prediction = target.mean() + ((test-train.mean())/train.std(ddof=0)).to_numpy() @ beta
        got = tables["predictions"].loc[f.first:f.last].ridge_price
        np.testing.assert_allclose(prediction, got, rtol=0, atol=1e-13)


def test_late_training_label_only_affects_later_folds(tmp_path, result, source):
    panel, streams = source
    demo(tmp_path, seed=2101, periods=180, count=6)
    path = tmp_path/(panel.symbols[0]+".csv")
    df = pd.read_csv(path, float_precision="round_trip")
    df.loc[161, ["open", "high"]] *= 1.4
    df.to_csv(path, index=False)
    other = MarketPanel.from_csv(tmp_path, panel.symbols)
    frozen = (study.Trial("ridge"), study.Trial("gru", True))
    forecast, *_ = study.forecast(other, streams, frozen, validation_end=panel.sessions[143])
    reference = result[1]["predictions"][list(forecast)]
    np.testing.assert_allclose(forecast.iloc[:108], reference.iloc[:108], atol=1e-12)
    assert (forecast.iloc[108:]-reference.iloc[108:]).abs().max().gt(1e-8).all()


def test_account_costs_realized_labels_and_paired_losses(result, source):
    _, t = result
    panel, _ = source
    x = t["predictions"]
    opening = panel.history("open", as_of=panel.sessions[-1])
    target = (opening.shift(-2)/opening.shift(-1)-1).stack().reindex(x.index)
    np.testing.assert_allclose(target, x.realized, equal_nan=True)
    for name, stats in t["metrics"].iterrows():
        assert stats.mse == pytest.approx((x[name]-target).pow(2).mean())
        assert stats.paired == 198
        assert stats.max_nav_error < 1e-8
        fills = t["fills"].loc[name]
        prices = np.array([opening.at[f.timeindex, f.symbol] for f in fills.itertuples()])
        orders = t["orders"].loc[name].set_index("order_id")
        assert len(orders) == stats.fills + stats.rejected + stats.cancelled
        for fill in fills.itertuples():
            decision = orders.at[fill.order_id, "datetime"]
            assert panel.sessions.get_loc(fill.timeindex) == panel.sessions.get_loc(decision) + 1
        np.testing.assert_allclose(fills.fill_price, prices*(1+np.where(fills.direction == "BUY", .0005, -.0005)))
        assert stats.commission == pytest.approx(np.maximum(1.30, .013*fills.quantity).sum())
        assert stats.slippage == pytest.approx(.0005*(prices*fills.quantity).sum())
        np.testing.assert_allclose(t["weights"][name].groupby(level=0).sum(), .9)
    for (name, baseline), row in t["mse_gaps"].iterrows():
        assert row.nobs == 33
        assert row["mean"] == pytest.approx(t["metrics"].at[name, "mse"]-t["metrics"].at[baseline, "mse"])


def test_sdf_training_normalization_and_independent_euler_errors(result):
    meta, t = result
    sample, kernels = t["pricing_sample"], t["pricing_kernels"]
    assert (meta["pricing"]["train"], meta["pricing"]["test"]) == (480, 240)
    assert (kernels.neural > 0).all()
    for kind in ("linear_gmm", "neural"):
        assert kernels[kind].iloc[:480].mean() == pytest.approx(1.)
        errors = sample[["call", "digital"]].mul(kernels[kind], axis=0).iloc[480:].mean()
        expected = np.sqrt(errors.pow(2).mean())
        assert meta["pricing"]["held_out_euler_rms"][kind] == pytest.approx(expected)


def test_sdf_held_assets_and_late_dates_not_used_in_fit(result):
    original, tables = result
    r, f, spec = pricing_sample()
    r.loc[r.index[:480], ["call", "digital"]] += 5.
    r.iloc[-15:] *= 10.
    f.iloc[-15:] = 5.
    report, after = price_kernel(r, f, **spec)
    assert report["training_loss"] == original["pricing"]["training_loss"]
    assert report["slope"] == original["pricing"]["slope"]
    pd.testing.assert_frame_equal(tables["pricing_kernels"].iloc[:-15], after["kernels"].iloc[:-15])
    assert report["held_out_euler_rms"] != original["pricing"]["held_out_euler_rms"]
