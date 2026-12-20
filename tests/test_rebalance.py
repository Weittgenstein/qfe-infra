from dataclasses import replace

import pytest

from qfe_infra.allocation import plan_target_orders
from qfe_infra.config import BacktestConfig
from qfe_infra.execution import SimulatedExecutionHandler


def plan(weights, *, cash=1000, pending=(), **options):
    config = BacktestConfig(".", ("A", "B", "C"), lot_size=10, minimum_commission=0,
                            commission_per_share=0)
    config = replace(config, **options)
    execution = SimulatedExecutionHandler(None, None, None, config)
    return plan_target_orders(weights, positions={"A": 0, "B": 55, "C": 0},
                              marks={"A": 10, "B": 10, "C": 10}, equity=1550,
                              available_cash=cash, pending=pending, config=config,
                              execution=execution)


def test_omit_exit_pending_and_split_odd_lots():
    assert plan({}) == []
    assert plan({"B": 0}, pending={"B"}) == []
    assert plan({"B": 0})[0].quantity == 55
    assert plan({"B": .2})[0].quantity == 20
    assert plan({"B": .5})[0].quantity == 10
    assert plan({"B": .35}) == []
    assert plan({"A": .01}) == []


def test_rotate_sell_first_and_share_budget_in_symbol_order():
    trades = plan({"C": .5, "B": 0, "A": .5}, cash=900, minimum_commission=20)
    assert [(t.symbol, t.direction, t.quantity) for t in trades] == [
        ("B", "SELL", 55), ("A", "BUY", 70), ("C", "BUY", 60)]
    assert 900 + sum(t.cash_change for t in trades) == 90


def test_costs_and_position_cap_reduce_purchase_by_whole_lots():
    assert plan({"A": 1}, minimum_commission=1)[0].quantity == 90
    assert plan({"A": 1}, commission_per_share=1, slippage_bps=100)[0].quantity == 90
    assert plan({"A": .5}, max_position_weight=.5, minimum_commission=160)[0].quantity == 60
    assert plan({"A": 1}, cash=99) == []
    assert plan({"B": 0}, cash=0, minimum_commission=551) == []


@pytest.mark.parametrize("weights", [
    {"A": -.1}, {"A": True}, {"A": float("nan")}, {"D": 0}, {"A": .6, "B": .5},
    {"A": .9},
])
def test_invalid_target_batch(weights):
    with pytest.raises(ValueError):
        plan(weights, max_position_weight=.8)
