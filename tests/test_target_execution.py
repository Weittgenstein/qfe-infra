import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.strategy import Strategy


class Schedule(Strategy):
    def __init__(self, bars, events, schedule):
        super().__init__(bars, events)
        self.schedule = schedule

    def calculate_signals(self, event):
        for weights in self.schedule.get(self.bars.bar_index, []):
            self.emit_targets(weights)


def engine_for(make_config, schedule, *, days=3, **options):
    config = make_config(symbols=("A", "B"), opens=(10,) * days, initial_capital=1000,
                         commission_per_share=0, minimum_commission=0, **options)
    return Backtest(config, strategy=Schedule, strat_params_dict={"schedule": schedule})


def test_add_reduce_hold_exit_and_audit(make_config, tmp_path):
    engine = engine_for(make_config, {
        1: [{"A": .4}, {"A": .5}], 2: [{"A": .8}], 3: [{"A": .3}],
        4: [{"B": 0}], 5: [{"A": 0}], 6: [{"B": 1}],
    }, days=6)
    result = engine.simulate_trading()
    assert result.positions.A.tolist() == [0, 0, 40, 80, 30, 30, 0]
    assert result.fills.quantity.tolist() == [40, 40, 50, 30]
    assert result.orders.status.tolist() == ["FILLED"] * 4 + ["CANCELLED"]
    assert result.equity.reserved_cash.tolist() == [0, 400, 400, 0, 0, 0, 0]
    assert engine.strategy.positions == {"A": 0, "B": 0}
    assert not engine.strategy.pending_symbols
    signals = pd.read_csv(result.save(tmp_path) / "signals.csv")
    assert signals.target_weight.tolist() == [.4, .5, .8, .3, 0, 0, 1]
    assert signals.signal_type.eq("TARGET").all()


ROTATE = {1: [{"B": 1}], 2: [{"A": 1, "B": 0}]}


def test_rotate_with_no_free_cash(make_config):
    result = engine_for(make_config, ROTATE).simulate_trading()
    assert result.orders.symbol.tolist() == ["B", "B", "A"]
    assert result.fills.direction.tolist() == ["BUY", "SELL", "BUY"]
    assert result.equity.available_cash.min() == 0
    assert result.equity.cash.iloc[-1] == 0
    assert result.positions.A.iloc[-1] == 100
    assert result.metadata["counts"] == {"signals": 3, "orders": 3, "fills": 3}


@pytest.mark.parametrize("bps,fee,b_open,accepted", [
    (0, 0, 40, True),       # Exactly at the cap.
    (100, 0, 39.8, False),  # A's slippage costs $3 before the B order.
    (100, 0, 39.7, True),
    (100, 1, 39.7, False),  # Both commissions count.
])
def test_same_open_buy_limit(make_config, bps, fee, b_open, accepted):
    config = make_config(symbols=("A", "B"), opens=(30, 30), closes=(30, 31),
                         initial_capital=1000, commission_per_share=0,
                         minimum_commission=fee, slippage_bps=bps, max_position_weight=.4)
    make_config(symbols=("B",), opens=(39, b_open), closes=(39, 35))
    schedule = {1: [{"A": .3, "B": .4}]}
    result = Backtest(config, strategy=Schedule, strat_params_dict={"schedule": schedule}).simulate_trading()

    # Rebuild a hypothetical two-fill ledger at the open, then the actual close.
    a_cost = 300 * (1 + bps / 10000) + fee
    b_cost = 10 * b_open * (1 + bps / 10000) + fee
    open_nav = 1000 - a_cost - b_cost + 300 + 10 * b_open
    assert (10 * b_open <= .4 * open_nav) == accepted
    assert result.orders.quantity.tolist() == [10, 10]
    assert result.order_updates.status.tolist() == [
        "SUBMITTED", "SUBMITTED", "FILLED", "FILLED" if accepted else "REJECTED",
    ]
    if not accepted:
        assert result.orders.reason.iloc[-1] == "max_position_weight exceeded"
    assert result.fills.symbol.tolist() == (["A", "B"] if accepted else ["A"])
    b_shares = 10 if accepted else 0
    cash = 1000 - a_cost - (b_cost if accepted else 0)
    assert result.positions.iloc[-1][["A", "B"]].tolist() == [10, b_shares]
    close = result.equity.iloc[-1]
    assert close.reserved_cash == 0
    assert close.commission == fee * (1 + accepted)
    assert close.cash == pytest.approx(cash)
    assert close.total == pytest.approx(cash + 310 + 35 * b_shares)


def test_same_open_partial_sale_leaves_remaining_shares_at_open(make_config):
    config = make_config(symbols=("A", "B"), opens=(30, 30, 30), initial_capital=1000,
                         commission_per_share=0, minimum_commission=0, slippage_bps=100,
                         max_position_weight=.4)
    make_config(symbols=("B",), opens=(39, 39, 39.63))
    schedule = {1: [{"A": .3}], 2: [{"A": .16, "B": .4}]}
    result = Backtest(config, strategy=Schedule, strat_params_dict={"schedule": schedule}).simulate_trading()

    # A's five remaining shares are worth $150 even though the sale pays $148.50.
    cash = 1000 - 10 * 30.30 + 5 * 29.70 - 10 * 39.63 * 1.01
    nav = cash + 5 * 30 + 10 * 39.63
    assert .4 * (nav - 1.50) < 396.30 < .4 * nav
    assert result.fills.direction.tolist() == ["BUY", "SELL", "BUY"]
    assert result.fills.quantity.tolist() == [10, 5, 10]
    assert result.positions.iloc[-1][["A", "B"]].tolist() == [5, 10]
    assert result.equity.cash.iloc[-1] == pytest.approx(cash)
    assert result.equity.total.iloc[-1] == pytest.approx(nav)


@pytest.mark.parametrize("split", [False, True])
def test_rotation_cannot_spend_missing_proceeds(make_config, split):
    engine = engine_for(make_config, ROTATE)
    path = engine.config.csv_dir / "B.csv"
    bars = pd.read_csv(path)
    bars.loc[2, ["open", "high", "low", "close"]] = [5, 6, 4, 5]
    if split:
        bars["div_cash"] = 0
        bars["split_factor"] = [1, 1, 2]
    bars.to_csv(path, index=False)
    engine = Backtest(engine.config, strategy=Schedule, strat_params_dict={"schedule": ROTATE})
    result = engine.simulate_trading()
    assert result.orders.status.tolist() == ["FILLED", "CANCELLED" if split else "FILLED", "REJECTED"]
    assert "cash" in result.orders.reason.iloc[-1]
    assert result.equity.cash.iloc[-1] == (0 if split else 500)
    assert result.positions.B.iloc[-1] == (200 if split else 0)
    assert result.positions.A.iloc[-1] == 0
    assert not engine.strategy.pending_symbols
    assert result.order_updates.status.tolist()[-1] == "REJECTED"


def test_invalid_batch_has_no_partial_orders(make_config):
    engine = engine_for(make_config, {1: [{"A": .5, "Z": .5}]})
    with pytest.raises(ValueError, match="Unknown target"):
        engine.simulate_trading()
    assert engine.portfolio.orders_dataframe().empty
    assert engine.portfolio.reserved_cash == 0


def test_target_warmup_guard(make_config):
    engine = engine_for(make_config, ROTATE, warmup_bars=1)
    with pytest.raises(ValueError, match="trading close"):
        engine.simulate_trading()


def test_sale_rejected_when_gap_leaves_fee_unfunded(make_config):
    config = make_config(symbols=("A", "B"), opens=(10., 10., 10.), initial_capital=1010,
                         commission_per_share=0, minimum_commission=10)
    path = config.csv_dir / "B.csv"
    bars = pd.read_csv(path)
    bars.loc[2, ["open", "high", "low", "close"]] = [.05, .06, .04, .05]
    bars.to_csv(path, index=False)
    result = Backtest(config, strategy=Schedule, strat_params_dict={"schedule": ROTATE}).simulate_trading()
    assert result.orders.status.tolist() == ["FILLED", "REJECTED", "REJECTED"]
    assert result.orders.quantity.tolist() == [100, 100, 98]
    assert "sell commission" in result.orders.reason.iloc[1]
    assert result.equity.cash.iloc[-1] == 0
    assert result.equity.commission.iloc[-1] == 10
    assert result.positions.B.iloc[-1] == 100
