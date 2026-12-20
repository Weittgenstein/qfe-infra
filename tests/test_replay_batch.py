"""Public fixed-share replay contract shared by Python and native accounts."""
from dataclasses import fields
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.replay import ReplayBatch
from qfe_infra.strategy import Strategy


@pytest.fixture(params=["python", "native"])
def library(request):
    if request.param == "native":
        return request.getfixturevalue("replay_library")
    return None


def test_compatible_import_and_default_backend(make_config):
    from qfe_infra.replay import ReplayBatch as Legacy

    assert Legacy is ReplayBatch
    result = ReplayBatch(make_config()).run(np.zeros((1, 3, 1), dtype=np.int64))
    assert result.metadata["backend"] == "python"
    assert result.metadata["library_sha256"] is None
    assert result.orders().empty
    assert result.ledger.nav.tolist() == [[100000] * 3]
    for index in (-1, 1, True):
        with pytest.raises(ValueError):
            result.orders(index)


def test_batch_matches_independent_strategy_runs_after_warmup(make_config, library):
    cfg = make_config(opens=(91, 10, 13, 20, 30), symbols=("Z", "A"), warmup_bars=1,
                      initial_capital=1000, minimum_commission=1, commission_per_share=.05)
    batch = ReplayBatch(cfg, library=library)
    days = pd.date_range("2024-01-02", periods=4, tz="UTC")
    assert batch.sessions.equals(days)
    changes = np.array([[[40, 10], [-20, -15], [2, 0], [-5, 0]],
                        [[80, 25], [0, 0], [0, 0], [0, 0]],
                        [[0, 0]] * 4], dtype=np.int64)
    result = batch.run(changes)
    assert result.sessions.equals(days)
    assert result.symbols == cfg.symbol_list
    assert result.metadata["backend"] == ("native" if library else "python")
    assert result.metadata["library_sha256"] == (sha256(library.read_bytes()).hexdigest() if library else None)
    assert result.ledger.reserved[:, -1].tolist() == [0, 0, 0]

    class Fixed(Strategy):
        def __init__(self, bars, events, schedule):
            super().__init__(bars, events)
            self.schedule = schedule

        def calculate_signals(self, event):
            if self.bars.trading_enabled:
                for symbol, amount in zip(self.symbol_list, self.schedule[days.get_loc(event.datetime)]):
                    if amount:
                        self.emit_shares(symbol, amount)

    for i, schedule in enumerate(changes):
        standalone = batch.run(schedule[None, ...])
        for field in fields(result.ledger):
            np.testing.assert_array_equal(getattr(result.ledger, field.name)[i],
                                          getattr(standalone.ledger, field.name)[0])
        rows = result.orders(account=i)
        pd.testing.assert_frame_equal(rows, standalone.orders())
        reference = Backtest(cfg, strategy=Fixed,
                             strat_params_dict={"schedule": schedule.tolist()}).simulate_trading()
        np.testing.assert_array_equal(result.ledger.positions[i], reference.positions.iloc[1:])
        for values, column in (("cash", "cash"), ("nav", "total"), ("commission", "commission"),
                               ("reserved", "reserved_cash")):
            np.testing.assert_allclose(getattr(result.ledger, values)[i], reference.equity[column].iloc[1:],
                                       rtol=0, atol=1e-9)
        for name in ("datetime", "symbol", "status", "reason", "updated_at"):
            assert rows[name].tolist() == reference.orders[name].tolist()
        assert rows.shares.tolist() == schedule[schedule != 0].tolist()
        actual = rows[rows.status == "FILLED"]
        for name in ("fill_price", "commission"):
            assert actual[name].tolist() == pytest.approx(reference.fills[name].tolist(), abs=1e-10)
    # First account buys and sells. Second account rejects one request at the
    # next open and one on submission. The idle account sees neither.
    assert result.orders().status.tolist() == ["FILLED"] * 3 + ["REJECTED", "FILLED", "CANCELLED"]
    assert result.orders(1).updated_at.tolist() == [days[1], days[0]]
    assert result.orders(2).empty


def test_input_is_copied_and_fingerprinted_in_logical_order(make_config, library):
    batch = ReplayBatch(make_config(symbols=("A", "B")), library=library)
    source = np.zeros((2, 3, 4), dtype=np.int64)
    source[1, 0, 2] = 4
    sliced = source[:, :, ::2]
    assert not sliced.flags.c_contiguous
    result = batch.run(sliced)
    fingerprint = result.metadata["quantities_sha256"]
    assert fingerprint == sha256(sliced.astype("<i8").tobytes()).hexdigest()
    assert batch.run(sliced.copy()).metadata["quantities_sha256"] == fingerprint
    source[:] = 0
    assert batch.run(sliced).metadata["quantities_sha256"] != fingerprint
    assert result.quantities[1, 0, 1] == 4
    assert result.orders(1).shares.tolist() == [4]
    assert result.ledger.positions[1, -1].tolist() == [0, 4]
    assert not result.quantities.flags.writeable
    assert all(not getattr(result.ledger, f.name).flags.writeable for f in fields(result.ledger))


def test_first_observation_before_warmup_distinguishes_missing_bar_from_nonmember(make_config, library):
    days = pd.date_range("2024-01-01", periods=5, tz="UTC")
    cfg = make_config(symbols=("A", "B"), opens=(10,) * 5, alignment="union",
                      sessions=days, start_date=days[2], warmup_bars=1)
    for symbol, keep in (("A", [0, 3, 4]), ("B", [3, 4])):
        path = cfg.csv_dir / f"{symbol}.csv"
        pd.read_csv(path).iloc[keep].to_csv(path, index=False)
    result = ReplayBatch(cfg, library=library).run(np.ones((1, 3, 2), dtype=np.int64))
    assert result.orders().reason.tolist()[:2] == ["missing closing bar", "outside universe"]
    assert result.ledger.positions.tolist() == [[[0, 0], [0, 0], [1, 1]]]


def test_actions_and_absent_bars_have_distinct_order_endings(make_config, library):
    cfg = make_config(opens=(10, 10, 5, 5, 6), alignment="union",
                      sessions=pd.date_range("2024-01-01", periods=5, tz="UTC"),
                      minimum_commission=0, commission_per_share=0)
    path = cfg.csv_dir / "AAPL.csv"
    pd.read_csv(path).assign(div_cash=[0, 0, 1, 0, 0], split_factor=[1, 1, 2, 1, 1]).drop(3).to_csv(
        path, index=False)
    batch = ReplayBatch(cfg, library=library)
    result = batch.run(np.array([[[10], [1], [-5], [1], [-20]]], dtype=np.int64))
    assert result.orders().reason.tolist() == ["", "split: prior share basis", "missing opening bar",
                                               "missing closing bar", "end_of_data: no future bar"]
    assert result.orders().updated_at.tolist() == list(batch.sessions[[1, 2, 3, 3, 4]])
    assert result.ledger.positions[0, :, 0].tolist() == [0, 10, 20, 20, 20]
    assert result.ledger.nav.tolist() == [[100000, 100000, 100010, 100010, 100030]]


def test_union_zero_volume_only_blocks_new_close_instructions(make_config, library):
    cfg = make_config(alignment="union")
    path = cfg.csv_dir / "AAPL.csv"
    pd.read_csv(path).assign(volume=[100, 0, 100]).to_csv(path, index=False)
    batch = ReplayBatch(cfg, library=library)
    quantity = np.array([[[1], [0], [0]]], dtype=np.int64)
    assert batch.run(quantity).orders().fill_price.tolist() == [101]
    quantity[0, 1, 0] = -1
    with pytest.raises(ValueError):
        batch.run(quantity)


@pytest.mark.parametrize("options", [{"heartbeat": .1}, {"max_turnover": 0.},
                                     {"alignment": "union", "universe_changes": ()}])
def test_configuration_cannot_silently_drop_constraints(make_config, options):
    with pytest.raises(ValueError):
        ReplayBatch(make_config(**options))


@pytest.mark.parametrize("bad", [
    np.zeros((0, 3, 1), dtype=np.int64), np.zeros((3, 1), dtype=np.int64),
    np.zeros((1, 2, 1), dtype=np.int64), np.zeros((1, 3, 2), dtype=np.int64),
    np.zeros((1, 3, 1), dtype=np.float64), np.zeros((1, 3, 1), dtype=np.int32),
    np.zeros((1, 3, 1), dtype=np.uint64), np.zeros((1, 3, 1), dtype=bool),
    np.full((1, 3, 1), -(2**63), dtype=np.int64),
])
def test_reject_invalid_dimensions_and_share_types(make_config, bad):
    batch = ReplayBatch(make_config())
    with pytest.raises(ValueError):
        batch.run(bad)


def test_intermediate_notional_overflow_aborts_both_backends(make_config, library):
    cfg = make_config(opens=(1e292,))
    batch = ReplayBatch(cfg, library=library)
    with pytest.raises(ValueError, match="overflow"):
        batch.run(np.full((1, 1, 1), np.iinfo(np.int64).max, dtype=np.int64))


def test_masked_instructions_never_execute_hidden_values(make_config, library):
    batch = ReplayBatch(make_config(), library=library)
    changes = np.ma.zeros((1, 3, 1), dtype=np.int64)
    changes[0, 0, 0] = 100
    changes[0, 0, 0] = np.ma.masked
    with pytest.raises(ValueError, match="unmasked"):
        batch.run(changes)


def test_large_credit_is_rounded_once_and_can_fund_the_next_purchase(make_config, library):
    cfg = make_config(opens=(1, 1, 1, 1), initial_capital=200_000_000,
                      minimum_commission=0, commission_per_share=0)
    path = cfg.csv_dir / "AAPL.csv"
    pd.read_csv(path).assign(low=1, div_cash=[0, 0, 1.13, 0], split_factor=1).to_csv(path, index=False)
    signed = np.array([[[200_000_000], [0], [226_000_000], [0]]], dtype=np.int64)
    result = ReplayBatch(cfg, library=library).run(signed)
    assert result.ledger.cash.tolist() == [[200_000_000, 0, 226_000_000, 0]]
    assert result.orders().status.tolist() == ["FILLED", "FILLED"]


def test_inexact_dividend_numerator_fails_explicitly(make_config, library):
    cfg = make_config(opens=(1, 1, 1), minimum_commission=0, commission_per_share=0)
    path = cfg.csv_dir / "AAPL.csv"
    pd.read_csv(path).assign(low=1, div_cash=["0", "0", "9007199254740993"], split_factor=1).to_csv(
        path, index=False)
    with pytest.raises(ValueError, match="overflow"):
        ReplayBatch(cfg, library=library).run(np.array([[[1], [0], [0]]], dtype=np.int64))
