from dataclasses import replace
import json
from itertools import product
import subprocess
import sys

import pytest
from qfe_infra.accounts.equity import Policy
from qfe_infra.accounts.sleeves import (Allocation, CAPITAL, FEES, NAMES, allocate, journal,
                                           metrics, plan, reconcile, replay, split, synthetic)


def test_crossing_allocates_actual_residual_only():
    assert allocate((5, 4, -3), 6, 101) == Allocation((2, 1, -3), (3, 3, 0), (51, 50, 0))
    assert allocate((5, 4, -3), 0, 0) == Allocation((2, 1, -3), (0, 0, 0), (0, 0, 0))
    assert allocate((4, -2, -2), 0, 0).internal == (4, -2, -2)
    assert split(100, (1, 1, 1)) == (34, 33, 33)
    for requests in product(range(-3, 4), repeat=3):
        for size in range(abs(sum(requests))+1):
            filled = -size if sum(requests) < 0 else size
            result = allocate(requests, filled, 101 if filled else 0)
            assert sum(result.external) == filled and sum(result.internal) == 0
            assert sum(result.costs) == (101 if filled else 0)
            for q, i, e, c in zip(requests, result.internal, result.external, result.costs, strict=True):
                assert abs(i)+abs(e) <= abs(q) and i*q >= 0 and e*q >= 0
                assert e or not c


@pytest.mark.parametrize("qty,fee", [(-2, 0), (4, 101), (0, 101), (True, 0)])
def test_impossible_fills(qty, fee):
    with pytest.raises(ValueError):
        allocate((4, -2, 1), qty, fee)


@pytest.mark.parametrize("rule", ["fixed", "minimum"])
def test_account_conservation_and_close_timing(rule):
    tape = synthetic()
    run = replay(tape, lambda ctx: rule)
    info = metrics(run)
    assert info["nav"] == CAPITAL*100+sum(v["pnl"] for v in info["books"].values())
    assert info["fees"] == sum(v["fees"] for v in info["books"].values()) > 0
    assert info["crossed"] > 0 and sum(v["transfers"] for v in info["books"].values()) == 0
    assert tuple(info["books"]) == NAMES
    assert not run.ledger[10].net.fills
    assert run.ledger[11].net.fills
    for i, r in enumerate(run.ledger):
        if r.plan:
            assert i >= 10 and i % 5 == 0 and r.plan.context.observations == min(i, 20)
            assert sum(r.plan.weights) == 10000 and min(r.plan.weights) >= 1000
        for f in r.net.fills:
            assert f.order.datetime.date() == tape[i-1].day
            assert f.price == tape[i].opens[f.order.symbol] and f.fee == FEES.commission(f.quantity)
        assert all(b.cash >= 0 and b.nav > 0 for b in r.books)
    choices = {r.plan.weights for r in run.ledger if r.plan}
    assert (len(choices) == 1) == (rule == "fixed")
    assert replay(tape[:41], lambda ctx: rule).ledger == run.ledger[:41]
    assert info["fees"] > metrics(replay(tape, lambda ctx: rule, policy=Policy()))["fees"] == 0
    json.dumps(journal(run), allow_nan=False)


def test_gaps_and_missing_opens_feed_actual_positions_back_to_optimizer():
    tape = list(synthetic(periods=17))
    baseline = replay(tape, lambda c: "minimum")
    tape[11] = replace(tape[11], opens={s: p*100 for s, p in tape[11].opens.items() if s != "C"})
    altered = replay(tape, lambda c: "minimum")
    assert baseline.ledger[:11] == altered.ledger[:11]
    assert metrics(altered)["unfilled"] >= 2
    assert not altered.ledger[11].net.fills
    assert all(not any(p) for p in altered.ledger[15].plan.context.positions)
    books = altered.ledger[11].books
    assert all(b.pnl == b.fees == 0 for b in books)
    assert sum(b.transfer for b in books) == 0
    assert tuple(b.cash for b in books) == split(CAPITAL*100, altered.ledger[10].plan.weights)


def test_limits_and_corruption():
    tape = synthetic(periods=25)
    run = replay(tape, lambda c: "expand")
    assert not run.orders and metrics(run)["rejected"] == 3
    ctx = run.ledger[10].plan.context
    assert plan(replace(ctx, picks=(1, 1, 1)), "fixed").rejection == "symbol_limit"
    assert plan(replace(ctx, cash=0), "fixed").rejection == "cash_limit"
    assert plan(replace(ctx, positions=((0, 0, 2000),)*3), "fixed").rejection == "turnover_limit"
    with pytest.raises(ValueError):
        replay(tape, lambda c: "sell")
    with pytest.raises(ValueError):
        replay(tape, lambda c: "minimum", policy=Policy(initial=".5"))
    real = replay(tape, lambda c: "fixed")
    row = real.ledger[11]
    for field in ("fees", "cash", "pnl", "nav", "transfer"):
        bad = replace(row.books[0], **{field: getattr(row.books[0], field)+1})
        ledger = real.ledger[:11]+(replace(row, books=(bad, *row.books[1:])),)+real.ledger[12:]
        with pytest.raises(ValueError, match="Ledger"):
            reconcile(replace(real, ledger=ledger), tape)


def test_cli(tmp_path):
    subprocess.run([sys.executable, "examples/strategy_books.py", "--output-dir", tmp_path], check=True)
    path, = tmp_path.glob("*/summary.json")
    report = json.loads(path.read_text())
    assert len(report["pairs"]) == 16 and report["path_se"] > 0
    assert all(r["free_fixed"]["fees"] == r["free_minimum"]["fees"] == 0 for r in report["pairs"])


def test_gap_exhausting_all_cash_cannot_produce_zero_nav_returns():
    prices = {"A": 100, "B": 100, "C": 10}
    tape = [replace(s, opens=dict(prices, C="98.99") if i == 11 else prices, closes=prices)
            for i, s in enumerate(synthetic(periods=16))]
    with pytest.raises(ValueError, match="unfunded"):
        replay(tape, lambda c: "fixed", capital=100)
