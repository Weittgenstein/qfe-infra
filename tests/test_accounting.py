from dataclasses import replace

import pytest

from qfe_infra import Backtest
from qfe_infra.event import FillEvent, OrderEvent


def test_duplicate_fill_is_idempotent_and_conflicting_duplicate_fails(make_config):
    engine = Backtest(make_config())
    engine.simulate_trading()
    fill = next(iter(engine.portfolio._fills_by_id.values()))
    before = dict(engine.portfolio.current_holdings)
    assert engine.portfolio.update_fill(fill) is False
    assert engine.portfolio.current_holdings == before
    assert engine.portfolio.current_positions == {"AAPL": 100}
    with pytest.raises(ValueError, match="conflicting"):
        engine.portfolio.update_fill(replace(fill, fill_price=fill.fill_price + 1))
    with pytest.raises(ValueError, match="terminal"):
        engine.portfolio.update_fill(replace(fill, fill_id="another-id"))


def test_bad_fill_does_not_mutate_account(make_config):
    engine = Backtest(make_config())
    engine.data_handler.update_bars()
    engine._drain_events()  # Submit the first close order.
    engine.data_handler.update_bars()
    event = engine.events.get_nowait()
    engine.portfolio.mark_to_market("open")
    outcome = next(engine.execution_handler.on_market(event))
    before = dict(engine.portfolio.current_holdings)
    with pytest.raises(ValueError, match="partial"):
        engine.portfolio.update_fill(replace(outcome, quantity=50))
    assert engine.portfolio.current_holdings == before
    assert engine.portfolio.current_positions["AAPL"] == 0
    assert engine.portfolio.order_status(outcome.order_id) == "SUBMITTED"


@pytest.mark.parametrize("quantity", [0, -1, 1.5, True])
def test_invalid_order_quantity(quantity):
    with pytest.raises(ValueError):
        OrderEvent("id", "strategy", "AAPL", "2024-01-01", "MKT", quantity, "BUY")


def test_limit_orders_are_not_silently_simulated_as_market():
    with pytest.raises(ValueError, match="MKT"):
        OrderEvent("id", "strategy", "AAPL", "2024-01-01", "LMT", 1, "BUY")



@pytest.mark.parametrize("bad", [0, True, 1.2, "5"])
def test_signed_request_requires_nonzero_whole_shares(bad):
    from qfe_infra.event import ShareChangeEvent

    with pytest.raises(ValueError, match="nonzero signed"):
        ShareChangeEvent("test", "A", "2024-01-01", bad)


def test_update_cannot_cancel_another_symbol_and_release_its_cash(make_config):
    from qfe_infra.event import OrderUpdate

    engine = Backtest(make_config())
    engine.data_handler.update_bars()
    engine._drain_events()
    order, = engine.execution_handler.pending_orders.values()
    before = engine.portfolio.reserved_cash
    forged = OrderUpdate(replace(order, symbol="other"), "CANCELLED", order.datetime)
    with pytest.raises(ValueError, match="conflicts"):
        engine.portfolio.apply_order_update(forged)
    assert engine.portfolio.order_status(order.order_id) == "SUBMITTED"
    assert engine.portfolio.reserved_cash == before > 0
