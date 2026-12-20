from dataclasses import replace
from datetime import date
from decimal import Decimal
from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra._reports import save_tables
from qfe_infra.accounts import sleeves, strategy_operation as op
from qfe_infra.datasets.calendar import expected_sessions
from qfe_infra.datasets.models import DailyBar


def test_constrained_parity_and_independent_grid():
    assert op._weights(np.eye(3)) == (3334, 3333, 3333)
    assert op._weights(np.diag([1., 4., 4.])) == (4500, 2750, 2750)
    assert op._weights(np.diag([1., 1., 1000.])) == (4500, 4500, 1000)
    assert op._weights(np.ones((3, 3))) == (3334, 3333, 3333)
    matrix = np.array([[.12, -.04, .02], [-.04, .22, .09], [.02, .09, .1]])
    w = np.array(op._weights(matrix))/10000
    grid = np.array([(i, j, 100-i-j) for i, j in product(range(10, 46), repeat=2)
                     if 10 <= 100-i-j <= 45])/100

    def loss(x):
        return ((x @ matrix)*x).sum(axis=-1)/np.prod(x, axis=-1)**(2/3)

    assert loss(w) <= loss(grid).min()+1e-7
    assert op._exposure(np.eye(3)*4, (3334, 3333, 3333), True) < 2500


def test_bad_optimizer_fails_closed_without_changing_mission_menu(monkeypatch):
    assert tuple(sleeves.REQUESTS) == ("fixed", "minimum", "reduce", "expand")
    monkeypatch.setattr(op, "optimize", lambda *a, **k: pd.Series([.2, .4, .4], index=list(sleeves.NAMES)))
    tape = sleeves.synthetic(periods=12)
    monkeypatch.setattr(op, "_matrix", lambda *args: np.eye(3))
    run = sleeves.replay(tape, lambda c: "risk_budget")
    assert run.ledger[10].plan.rejection == "infeasible" and not run.orders
    with pytest.raises(ValueError, match="intent"):
        sleeves.plan(run.ledger[10].plan.context, "risk_budget")


def test_causal_alarm_window_and_partial_horizon():
    base = sleeves.synthetic(2701)
    stressed = op.scenario(base, "combined")
    first = op.EVENTS[0]
    assert stressed[:first] == base[:first]
    assert not stressed[first].opens and stressed[first+1].opens
    assert stressed[first+1].closes["A"] == (base[first+1].closes["A"]*Decimal(".9")).quantize(
        Decimal(".01"), rounding="ROUND_HALF_UP")
    run = sleeves.replay(stressed, lambda c: "risk_budget")
    for i in (first, first+1, 41):
        partial = sleeves.replay(stressed[:i], lambda c: "risk_budget")
        assert partial.ledger == run.ledger[:i]
    assert all(not any(b.external) and not any(b.internal) for b in run.ledger[first].books)
    assert run.ledger[first-1].net.working
    assert not run.ledger[first].net.working
    assert sleeves.replay(base, lambda c: "risk_budget").ledger[:first] == run.ledger[:first]
    row = run.ledger[35]
    ctx = row.plan.context
    for t, pick, w in zip(row.plan.targets, ctx.picks, row.plan.weights, strict=True):
        assert t[pick] == ctx.nav*w*2500//(10**8*ctx.prices[pick])
    with pytest.raises(ValueError, match="missing|Missing"):
        op.budget_plan(ctx, stressed[10:36], run.ledger[29:34], sleeves.FEES)
    with pytest.raises(ValueError, match="optimization"):
        altered = replace(row, plan=replace(row.plan, weights=(3334, 3333, 3333)))
        sleeves.reconcile(replace(run, ledger=run.ledger[:35]+(altered,)+run.ledger[36:]), stressed)


def test_paired_audit_and_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "SEEDS", (2701,))
    summary, tables = op.operation_study()
    root = save_tables(tmp_path, summary, tables)
    assert json.loads((root/"summary.json").read_text())["reconciled"] == 8
    accounts, days, books = (tables[k] for k in ("accounts", "daily", "books"))
    assert len(days) == 8*72 and len(books) == 3*len(days)
    assert (accounts.groupby(level="scenario").tape_sha256.nunique() == 1).all()
    assert (books.groupby(level=days.index.names).pnl.sum() == days.pnl.sort_index()).all()
    assert (books.groupby(level=days.index.names).transfer.sum() == 0).all()
    assert (days.groupby(level=accounts.index.names).pnl.sum() == accounts.pnl.sort_index()).all()
    assert (accounts[list(sleeves.NAMES)].sum(axis=1) == accounts.pnl).all()
    expected = accounts.xs("risk_budget", level="rule").pnl - accounts.xs("fixed", level="rule").pnl
    assert tables["pairs"].pnl.equals(expected)
    events = tables["events"]
    assert len(events) == 16 and events.detected.all() and events.delay.eq(0).all()
    assert not events.base_same_day.any()
    assert (accounts.xs("outage", level="scenario").missed > 0).all()
    dynamic = tables["decisions"].xs("risk_budget", level="rule")
    assert dynamic.target_volatility.max() <= .15+1e-12
    assert dynamic.loc[dynamic.recent_alarm, "request_bp"].le(2500).all()
    assert dynamic.recent_alarm.any()
    euler = books.groupby(level=days.index.names).contribution.sum().reindex(days.index)
    np.testing.assert_allclose(euler, days.annualized_volatility.fillna(0), atol=1e-14)


def test_fault_not_detected_is_never_replaced_by_volatility():
    rows = [dict(net_loss=False, book_loss=False, volatility=True, day=str(i),
                 missed=0, pnl=0) for i in range(41)]
    base = [r.copy() for r in rows]
    rows[36]["book_loss"] = True
    events = list(op._events("shock", rows, base))
    assert [r["delay"] for r in events] == [None, 0]


def test_snapshot_requires_complete_action_free_integer_cents(monkeypatch):
    days = sorted(expected_sessions("XNYS", date(2018, 1, 1), date(2018, 12, 31)))
    prices = {name: {d: DailyBar(d, 21, 23, 19, 20, 1000) for d in days} for name in ("AMD", "AMZN")}
    monkeypatch.setattr(op, "checksum", lambda _: "snapshot")
    monkeypatch.setattr(op, "read_complete_snapshot", lambda _: (days, prices))
    assert len(op._archive(".")[1]) == 251
    stock = prices["AMD"]
    bar = stock[days[1]]
    for bad in (replace(bar, div_cash=1), replace(bar, split_factor=2), replace(bar, volume=0),
                replace(bar, close="20.001")):
        stock[days[1]] = bad
        with pytest.raises(ValueError):
            op._archive(".")
    days.pop()
    with pytest.raises(ValueError, match="complete"):
        op._archive(".")
