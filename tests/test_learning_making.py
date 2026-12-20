from math import exp, log

import numpy as np
import pytest

from qfe_infra.learning import making as mm


def test_quote_reservation_center_and_capped_inventory():
    policy = mm.benchmark(True)
    for (t, q), (b, a) in policy.items():
        assert policy[t, -q] == (a, b)
        assert (b == 0) == (q == 2)
        assert (a == 0) == (q == -2)
        if abs(q) < 2:
            reserve = 100-q*.08*4*(4-t)
            width = 2+2*log(1+.08/.5)/.08+.08*4*(4-t)
            assert b == round(100-(reserve-width/2))
            assert a == round(reserve+width/2)-100


@pytest.mark.parametrize("side", [-1, 1])
def test_queue_ahead_and_behind(side):
    assert mm._quote(3, 3, side, 3, 1, False) == (-side, 3)
    assert mm._quote(3, 3, side, 3, 1, True) == (0, 0)
    assert mm._quote(3, 3, side, 3, 2, True) == (-side, 3)
    assert mm._quote(4, 4, side, 4, 1, False) == (0, 0)
    assert mm._quote(4, 4, side, 3, 2, False) == (0, 0)


def test_fill_cash_and_adverse_selection():
    path = [[1, 3, 1, -1]]*4
    base, _ = mm.make(path, mm.benchmark(False), "base")
    stressed, detail = mm.make(path, mm.benchmark(False), "adverse")
    assert [d["inventory"] for d in detail] == [-1, -2, -2, -2]
    assert stressed == dict(capture=6, inventory_move=-14, fees=2, pnl=-10, abs_inventory=2, filled=2)
    assert detail[-1]["cash"] == 206
    assert base["pnl"] == 18 and base["inventory_move"] == 14


def test_cara_terminal_choice_against_exact_menu():
    paths = mm.scenarios(922, 48)
    policy = mm.train(paths)

    def cost(q, bid, ask):
        loss = 0.
        for path in paths:
            side, reach, n, shock = path[-1]
            distance = ask if side == 1 else bid
            filled = bool(distance and reach >= distance and (distance <= 3 or n > 1))
            pnl = (distance-1)*filled+(q-side*filled)*2*shock
            loss += exp(-.08*pnl)
        return loss
    for q in range(-2, 3):
        bids = [0] if q == 2 else range(1, 6)
        asks = [0] if q == -2 else range(1, 6)
        assert cost(q, *policy[3, q]) == pytest.approx(min(cost(q, b, a) for b in bids for a in asks))


def test_invalid_quote_and_incomplete_paths():
    with pytest.raises(ValueError):
        mm.train([])
    policy = mm.benchmark(True)
    policy[0, 0] = (0, 1)
    with pytest.raises(ValueError):
        mm.make(mm.scenarios(130, 1)[0], policy, "base")
    with pytest.raises(ValueError):
        mm.make([], policy, "base")
