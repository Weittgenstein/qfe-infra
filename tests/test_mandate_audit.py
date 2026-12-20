from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import sqlite3

import pytest

from qfe_infra.experiments.archive import digest
from qfe_infra.mandate_audit import audit_mandate
from qfe_infra.paper import account
from qfe_infra.paper.account import Account, Conflict
from qfe_infra.paper.market import Action, CENT, Tick, USD, ticks, units

ORIGIN = datetime(2024, 1, 2, 14, tzinfo=timezone.utc)
PRICES = (("A", 10*USD+1), ("B", 25*USD))


def tick(seq, prices=PRICES, **options):
    stamp = ORIGIN+timedelta(days=(seq-1)//2, hours=0 if seq % 2 else 6)
    return Tick(seq=seq, kind="open" if seq % 2 else "close", at=stamp,
                received_at=stamp+timedelta(seconds=1), prices=prices, **options)


def ready(root, *, period=None, expiry=10*86400, **limits):
    broker = Account.create(root, "desk", clock="replay")
    broker.advance(tick(1))
    broker.advance(tick(2))
    if period:
        broker.supervise(period)
    end = broker.status().watermark+timedelta(seconds=expiry)
    permit = broker.authorize("first", expires_at=end, paper_orders=True, **limits)
    return broker, permit


def audit(broker, *, tip=None):
    return audit_mandate(broker.path.parent, paper_account=broker.account,
                         expected_checksum=broker.verify() if tip is None else tip)


def test_cash_shares_and_every_notice_across_partial_fill_split_and_exit(tmp_path):
    a, permit = ready(tmp_path, max_orders=6)
    a.submit(permit, 2, {"B": 60, "A": 7})
    extended = a.renew(permit, expires_at=permit.expires_at+timedelta(days=1), paper_orders=True)
    assert a.status().used == 2 and len(a.status().working) == 2
    a.advance(tick(3, capacity=(("A", 3),)))
    a.advance(tick(4))
    a.submit(extended, 4, {"A": 2, "B": -4})
    a.advance(tick(5, actions=(Action(symbol="A", numerator=2, dividend=7),
                               Action(symbol="B", dividend=5))))
    a.advance(tick(6))
    a.submit(extended, 6, {"B": -2})
    a.advance(tick(7, PRICES[:1], exits=(("B", None),)))
    assert a.status().balance.nav is None
    a.advance(tick(8, PRICES[:1]))
    a.advance(tick(9, PRICES[:1], exits=(("B", 2*USD+1),)))
    a.advance(tick(10, PRICES[:1]))
    a.submit(extended, 10, {"A": -1})
    a.stop()
    report = audit(a)
    assert report["counts"] == dict(create=1, authorize=1, submit=4, renew=1, tick=10, stop=1)
    assert report["notices"] == dict(filled=2, partial=1, cancelled=4, split=1, dividend=2, exit=2)
    assert report["cancellation_reasons"] == dict(capacity=1, split=1, delisted=1, halted=1)
    assert (report["orders"], report["fills"], report["cancelled"]) == (6, 3, 4)
    fees = (101+120+101)*CENT
    dividend = 3*7+60*5
    exit_cash = 56*(2*USD+1)
    cash = 100_000*USD-3*(10*USD+1)-56*25*USD-fees+dividend+exit_cash
    assert report["dividends"] == dividend and report["exit_proceeds"] == exit_cash
    assert report["cash"] == cash and report["positions"] == {"A": 6}
    assert report["nav"] == cash+6*(10*USD+1) and report["fees"] == fees
    assert permit.key not in json.dumps(report) and extended.key not in json.dumps(report)


@pytest.mark.parametrize("expiry,why", [(120, "expired"), (121, "supervisor_gap")])
def test_expiry_precedes_missed_supervision_and_reauthorization(tmp_path, expiry, why):
    a, old = ready(tmp_path, period=60, expiry=expiry)
    a.submit(old, 2, {"A": 4})
    deadline = a.status().watermark+timedelta(seconds=120)
    a.heartbeat(as_of=deadline)
    a.supervise(60)
    new = a.authorize("handover", expires_at=deadline+timedelta(minutes=5), paper_orders=True)
    a.revoke(new)
    a.stop()
    report = audit(a)
    assert report["cancellation_reasons"] == {why: 1} and report["counts"]["authorize"] == 2
    assert report["counts"]["supervise"] == 2 and report["counts"]["revoke"] == 1
    assert report["cash"] == report["nav"] == report["capital"]


def test_revoke_and_replay_keep_effect_digest_independent_of_random_keys(tmp_path):
    reports = []
    for replay in (False, True):
        a, m = ready(tmp_path/str(replay))
        a.submit(m, 2, {"A": 4})
        if replay:
            a = Account(a.path.parent, a.account, expected_checksum=a.verify())
            a.heartbeat()
            assert a.advance(tick(2)).duplicate and a.submit(m, 2, {"A": 4}).duplicate
        a.revoke(m)
        a.advance(tick(3))
        a.stop()
        reports.append(audit(a))
    left, right = reports
    assert left["checksum"] != right["checksum"] and left["ledger_sha256"] == right["ledger_sha256"]
    assert left["cancellation_reasons"] == right["cancellation_reasons"] == {"revoked": 1}
    assert left["fills"] == right["fills"] == 0


@pytest.mark.parametrize("cap,reason", [(42000, "notional_limit"), (90000, "exposure_limit")])
def test_gap_cannot_fill_above_budget(tmp_path, cap, reason):
    a, m = ready(tmp_path, max_order_atoms=cap*USD)
    a.submit(m, 2, {"A": 4000})
    a.advance(tick(3, (("A", 20*USD),)))
    a.stop()
    report = audit(a)
    assert report["cancellation_reasons"] == {reason: 1} and not report["positions"]


def test_exact_tip_terminal_stop_and_unpriced_holdings(tmp_path):
    a, m = ready(tmp_path)
    a.submit(m, 2, {"A": 1})
    with pytest.raises(Conflict, match="open mandate"):
        audit(a)
    a.advance(tick(3))
    a.stop()
    stopped = a.verify()
    assert audit(a, tip=stopped)["positions"] == {"A": 1}
    a.advance(tick(4, ()))
    with pytest.raises(Conflict, match="terminal checksum"):
        audit(a, tip=stopped)
    with pytest.raises(Conflict, match="unpriced"):
        audit(a)
    a.advance(tick(5, (), exits=(("A", 0),)))
    assert not audit(a)["positions"]
    with pytest.raises(ValueError):
        audit_mandate(tmp_path, paper_account="../desk", expected_checksum=a.verify())
    with pytest.raises(ValueError):
        audit_mandate(tmp_path, paper_account="desk", expected_checksum=None)


def test_independent_book_detects_native_matching_error_even_if_account_balances(tmp_path, monkeypatch):
    original = account.settle

    def truncate(balance, event, working, **kw):
        if event.seq == 3:
            event = event.model_copy(update={"capacity": (("A", 1),)})
        return original(balance, event, working, **kw)

    monkeypatch.setattr(account, "settle", truncate)
    a, m = ready(tmp_path)
    a.submit(m, 2, {"A": 4})
    a.advance(tick(3))
    a.stop()
    assert a.verify() and a.status().balance.positions == (("A", 1),)
    with pytest.raises(Conflict, match="individual settlement"):
        audit(a)


def test_key_rotation_cannot_reset_cumulative_order_usage(tmp_path, monkeypatch):
    transition = account._transition

    def refund(prior, kind, now, data):
        receipt = transition(prior, kind, now, data)
        if kind == "renew":
            return account.Receipt(receipt.state.model_copy(update={"used": 0}))
        return receipt

    monkeypatch.setattr(account, "_transition", refund)
    a, permit = ready(tmp_path, max_orders=1)
    a.submit(permit, 2, {"A": 1})
    a.renew(permit, expires_at=permit.expires_at+timedelta(days=1), paper_orders=True)
    a.stop()
    assert a.verify() and not a.status().working
    with pytest.raises(Conflict, match="mandate or ticket continuity"):
        audit(a)


def test_request_source_is_checked_even_with_a_self_consistent_new_chain(tmp_path):
    a, m = ready(tmp_path)
    a.submit(m, 2, {"A": 4})
    a.stop()
    with sqlite3.connect(a.path) as db:
        db.execute("UPDATE journal SET request='submit/999' WHERE kind='submit'")
        chain = ""
        for row in db.execute("SELECT * FROM journal ORDER BY number").fetchall():
            chain = digest([chain, *row[:-1]])
            db.execute("UPDATE journal SET checksum=? WHERE number=?", (chain, row[0]))
        db.execute("UPDATE head SET checksum=?", (chain,))
    with pytest.raises(Conflict):
        a.verify()  # The initial trusted tip detects a fork.
    with pytest.raises(Conflict, match="request binding"):
        audit(a, tip=chain)


def test_reject_altered_intermediate_notice(tmp_path):
    a, m = ready(tmp_path)
    a.submit(m, 2, {"A": 1})
    a.advance(tick(3))
    a.stop()
    anchor = a.verify()
    with sqlite3.connect(a.path) as db:
        db.execute("UPDATE journal SET notices='[]' WHERE request='tick/3'")
    with pytest.raises(Conflict, match="history mismatch"):
        audit(a, tip=anchor)


def test_daily_crosscheck_against_decimal_snapshot_reference(tmp_path):
    pytest.importorskip("exchange_calendars")
    from qfe_infra.datasets.export import export_snapshot
    from qfe_infra.paper.reference import reference

    class Source:
        def query(self, **kwargs):
            return {"A": [(date(2024, 1, i), Decimal(price), Decimal(price), Decimal(price),
                           Decimal(price), 100, "id", "America/New_York", "USD", dividend, split)
                          for i, price, dividend, split in [(2, "10", 0, 1), (3, "10.123456789123", 0, 1),
                                                             (4, "6", ".31", 2), (5, "12", ".03", ".5")]]}

    path = export_snapshot(Source(), tmp_path/"data", vendor="FIXTURE", exchange="XNAS",
                           tickers=["A"], start=date(2024, 1, 2), end=date(2024, 1, 5), include_actions=True)
    benchmark = reference(path)
    a = Account.create(tmp_path, "desk", clock="replay")
    for event in ticks(path):
        closing = a.advance(event).state.balance
        if event.kind == "close":
            day = benchmark[event.seq//2-1]
            assert closing.positions == day.positions
            assert (closing.cash, closing.nav, closing.fees) == tuple(map(units, (day.cash, day.nav, day.fees)))
            if event.seq == 2:
                m = a.authorize("buy", expires_at=ORIGIN+timedelta(days=7), paper_orders=True)
                a.submit(m, 2, {"A": 7})
    a.stop()
    report = audit(a)
    assert report["nav"] == units(benchmark[-1].nav) and report["positions"] == dict(benchmark[-1].positions)
    assert report["dividends"] == sum(units(day.dividends) for day in benchmark)
