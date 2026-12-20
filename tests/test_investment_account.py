from copy import deepcopy

import pytest

from qfe_infra.investment import Account, Intent, Mandate, Put, audit

SIGNAL = "2025-01-02T21:00Z"
OPEN = "2025-01-03T14:30Z"
REPLY = "2025-01-03T14:31Z"
CLOSE = "2025-01-03T21:00Z"
EXPIRY = "2025-01-06T21:00Z"


def test_partial_fill_retry_cancel_and_next_decision():
    book = Account(10100)
    assert book.approve(Intent("REBALANCE", {"A": 100}), SIGNAL, {"A": 100}) == {"A": 100}
    with pytest.raises(ValueError):
        book.submit("A", 100, 100, SIGNAL)
    with pytest.raises(ValueError):
        book.submit("A", 101, 100, OPEN)
    order = book.submit("A", 100, 100, OPEN)
    assert book.reserved == 10100 and book.free == 0
    with pytest.raises(ValueError):
        book.receive(order, "abc", 40, 101, OPEN, REPLY)
    assert book.receive(order, "abc", 40, 98, OPEN, REPLY)
    assert book.free == 80 and book.reserved == 6060
    with pytest.raises(ValueError):
        book.approve(Intent("HOLD"), CLOSE, {"A": 110})
    with pytest.raises(ValueError):
        book.end(REPLY)
    book.cancel(order, REPLY)
    book.end(REPLY)
    assert not book.receive(order, "abc", 40, 98, OPEN, CLOSE)
    with pytest.raises(ValueError):
        book.receive(order, "abc", 30, 98, OPEN, CLOSE)
    assert book.cash == book.free == 6140 and book.positions == {"A": 40}
    for action in ("HOLD", "ABSTAIN", "BLOCKED"):
        assert book.approve(Intent(action), CLOSE, {"A": 110}) == {}
        book.end(CLOSE)
    assert book.approve(Intent("REDUCE", {"A": 30}), CLOSE, {"A": 110}) == {"A": -10}
    book.end(CLOSE)
    assert audit(book) == dict(cash=6140, positions={"A": 40}, fills=1, fees=40)
    saved = deepcopy(book.events)
    for row, field in ((2, "fee"), (1, "reserved"), (3, "quantity"), (2, "cash")):
        book.events[row][field] += 1
        with pytest.raises(ValueError):
            audit(book)
        book.events = deepcopy(saved)


def test_no_unapproved_order_or_cash_advance():
    for mandate in (Mandate(enabled=False), Mandate(max_name=199), Mandate(assets={"B"}),
                    Mandate(reserve=100)):
        book = Account(210, mandate=mandate)
        assert book.approve(Intent("REBALANCE", {"A": 2}), SIGNAL, {"A": 100}) == {}
        with pytest.raises(ValueError):
            book.submit("A", 1, 99, OPEN)
        book.end(CLOSE)
        audit(book)
    book = Account(210)
    book.approve(Intent("REBALANCE", {"A": 2}), SIGNAL, {"A": 100})
    with pytest.raises(ValueError):
        book.submit("A", 2, 105, OPEN)
    with pytest.raises(ValueError):
        Intent("EXIT", {"A": 1})
    with pytest.raises(ValueError):
        Intent("ABSTAIN", {"A": 0})


def test_cash_settled_put_and_corporate_actions():
    p = Put("X", "INDEX", 100, EXPIRY)
    book = Account(2500, puts=[p])
    changes = book.approve(Intent("REBALANCE", {"A": 2, "X": 1}), SIGNAL, {"A": 500, "X": 12})
    for k, n in changes.items():
        price = 500 if k == "A" else 12
        order = book.submit(k, n, price, OPEN)
        book.receive(order, k, n, price, OPEN, OPEN)
    book.end(REPLY)
    assert book.cash == 297
    book.distribute("A", CLOSE, dividend=5, split=2)
    assert book.nav({"A": 250, "X": 0}) == 1307
    with pytest.raises(ValueError):
        book.approve(Intent("HOLD"), EXPIRY, {"A": 250, "X": 20})
    book.expire(EXPIRY, {"INDEX": 80})
    book.expire(EXPIRY, {"INDEX": 80})
    assert audit(book)["cash"] == 2307 and book.positions == {"A": 4}
    with pytest.raises(ValueError):
        book.approve(Intent("REBALANCE", {"X": 1}), EXPIRY, {"A": 250, "X": 20})


def test_missing_forecasts_do_not_liquidate(make_config):
    import numpy as np
    pytest.importorskip("sklearn")
    from quant_engine.factors import FactorEngine
    from quant_engine.ml import FeatureSpec
    from quant_engine.ml.models import ModelSpec
    from quant_engine.ml.replay import forecast_config
    from quant_engine.ml.rolling import walk_forward
    from quant_engine.risk.replay import _replay_verified
    from quant_engine.universe import MarketPanel

    symbols = ("B", "A", "C", "D")
    cfg = make_config(opens=range(100, 160), symbols=symbols, alignment="union", max_turnover=.25)
    rng = np.random.default_rng(12)
    for s in symbols:
        make_config(opens=100*np.exp(rng.normal(0, .01, 60).cumsum()), symbols=(s,))
    panel = MarketPanel.from_csv(cfg.csv_dir, symbols)
    engine = FactorEngine(panel)
    run = walk_forward(engine, FeatureSpec(["REV_5"]), [ModelSpec("ridge")], horizon=2,
                       train_end=panel.sessions[29], validation_end=panel.sessions[44])
    cfg = forecast_config(cfg, run, engine)
    # Inject a data outage *after* the public provenance check.
    run.predictions.loc[run.sessions[3]:, "prediction"] = np.nan
    replay = _replay_verified(cfg, run, engine, frequency="daily", window=20, minimum=15)
    unavailable = replay.decisions.iloc[3:]
    assert (unavailable.action == "ABSTAIN").all() and unavailable.invested.min() > .25
    assert (unavailable.filled_turnover == 0).all()
    assert unavailable.volatility.isna().all()
