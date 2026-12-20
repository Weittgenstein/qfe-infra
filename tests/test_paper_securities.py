"""Only synthetic deliveries. Snapshot counts and the offline digest are in the guide."""
from datetime import date, datetime, timedelta, timezone

import pytest

from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.paper.contract import Conflict
from qfe_infra.paper.market import Action, Tick, USD, units
from qfe_infra.paper.securities import with_history
from qfe_infra.paper.settlement import Balance, Ticket, settle
from qfe_infra.universe.historical import djia_sample


def fact(uid, field, value, effective=2, published=1, available=None):
    return Fact(uid, field, value, date(2024, 1, effective), f"2024-01-{published:02}T12:00:00Z",
                f"2024-01-{available or published:02}T18:00:00Z", "fixture", f"v{published}")


def event(day, kind="open", *, month=1, delay=1, **data):
    stamp = datetime(2024, month, day, 15 if kind == "open" else 21, tzinfo=timezone.utc)
    return Tick(seq=2*day-int(kind == "open"), kind=kind, at=stamp,
                received_at=stamp+timedelta(seconds=delay), **data)


def test_ticker_rename_maps_quotes_actions_and_capacity_without_resetting_holdings():
    history = SecurityHistory([
        fact("ID2", "ticker", "AAA"), fact("ID2", "ticker", "BBB", effective=3),
        fact("ID2", "member", True), fact("ID1", "ticker", "ZZZ"), fact("ID1", "member", True)])
    old = event(2, "close", prices=(("AAA", 60*USD), ("ZZZ", 11*USD)))
    new = event(3, prices=(("BBB", 40*USD), ("ZZZ", 10*USD)), capacity=(("BBB", 3), ("ZZZ", 1)),
                actions=(Action(symbol="BBB", dividend=7, numerator=3, denominator=2),
                         Action(symbol="ZZZ", dividend=USD)))
    earlier, opening = with_history([old, new], history)
    assert earlier.prices == (("ID1", 11*USD), ("ID2", 60*USD))
    assert opening.prices == (("ID1", 10*USD), ("ID2", 40*USD))
    assert opening.capacity == (("ID1", 1), ("ID2", 3))
    assert [a.symbol for a in opening.actions] == ["ID1", "ID2"]
    assert earlier.members == opening.members == ("ID1", "ID2")
    assert new.actions[0].symbol == "BBB" and new.members is None
    before = Balance(cash=0, positions=(("ID1", 1), ("ID2", 4)), marks=earlier.prices)
    after, changes = settle(before, opening, (Ticket(client_id="exit", symbol="ID2", signed=-4),))
    assert after.positions == (("ID1", 1), ("ID2", 6)) and after.cash == USD+28
    assert changes[-1].reason == "split" and after.nav == before.nav+28


@pytest.mark.parametrize("value", [0, 3.125, 1e-12])
def test_ticker_reused_after_exit_and_unknown_proceeds_settle_once(value):
    history = SecurityHistory([
        fact("FIRST", "ticker", "A"), fact("FIRST", "member", True), fact("FIRST", "suspended", True),
        fact("FIRST", "delisting", None, 3, 2), fact("FIRST", "delisting", value, 3, 3),
        fact("SECOND", "ticker", "A", 3), fact("SECOND", "member", True, 3)])
    raw = [event(day, kind, prices=(("A", 7*USD),))
           for day in (2, 3, 4, 5) for kind in ("open", "close")]
    tape = list(with_history(iter(raw), history))
    assert tape[0].suspended == ("FIRST",) and tape[1].prices == (("FIRST", 7*USD),)
    assert tape[2].exits == (("FIRST", None),) and not tape[2].suspended
    assert all(t.prices == (("SECOND", 7*USD),) and t.members == ("SECOND",) for t in tape[2:])
    assert all(not t.exits for t in tape[1::2])
    assert list(with_history(raw[4:], history)) == tape[4:]
    balance = Balance(cash=0, positions=(("FIRST", 2),))
    exit_notices = []
    for tick in tape:
        balance, notices = settle(balance, tick)
        exit_notices.extend(n for n in notices if n.kind == "exit")
        if tick.day.day == 3:
            assert balance.nav is None and balance.positions == (("FIRST", 2),)
    payout = units(str(value))
    assert [n.price for n in exit_notices] == [None, payout]
    assert not balance.positions and balance.cash == balance.nav == 2*payout


def test_delisting_correction_cannot_change_a_settled_amount():
    history = SecurityHistory([fact("DEAD", "delisting", 0), fact("DEAD", "delisting", 4.2, published=2)])
    early, corrected = with_history([event(2), event(3)], history)
    paid, _ = settle(Balance(cash=0, positions=(("DEAD", 2),)), early)
    with pytest.raises(Conflict, match="Revision"):
        settle(paid, corrected)
    assert paid.nav == 0


@pytest.mark.parametrize("value", [0.1+0.2, 1e-13, 10**20])
def test_unrepresentable_payout_is_not_rounded_or_replaced_with_unknown(value):
    history = SecurityHistory([fact("ISSUER", "delisting", value, effective=3)])
    stream = with_history([event(2), event(3)], history)
    assert not next(stream).exits
    with pytest.raises(ValueError):
        next(stream)


def test_missing_quotes_are_distinct_from_explicit_suspensions():
    history = SecurityHistory([fact("ID", "ticker", "AAA"), fact("ID", "member", True),
                               fact("ID", "suspended", True, 3), fact("ID", "suspended", False, 4),
                               fact("NOQUOTE", "member", True)])
    first, paused, resumed = with_history([event(2), event(3, prices=(("AAA", USD),)), event(4)], history)
    assert first.members == paused.members == resumed.members == ("ID", "NOQUOTE")
    assert first.prices == resumed.prices == first.suspended == resumed.suspended == ()
    assert not any(t.exits for t in [first, paused, resumed])
    after, (notice,) = settle(Balance(cash=0, positions=(("ID", 1),)), paused,
                              (Ticket(client_id="sell", symbol="ID", signed=-1),))
    assert after.nav == USD and notice.reason == "suspended"


def test_late_revisions_use_publication_session_not_receipt_and_do_not_look_ahead():
    initial = [fact("ID", "ticker", "AAA"), fact("ID", "member", True)]
    later = [fact("ID", "member", False, 2, 2, 4), fact("ID", "suspended", True, 2, 4, 2)]
    prefix = [event(4, delay=86400), event(4, "close", delay=86400)]
    expected = list(with_history(prefix, SecurityHistory(initial)))

    def stream():
        yield from prefix
        yield event(5)
        raise AssertionError("read beyond requested prefix")

    mapped = with_history(stream(), SecurityHistory(initial+later))
    assert [next(mapped), next(mapped)] == expected
    assert all(t.members == ("ID",) and not t.suspended for t in expected)
    changed = next(mapped)
    assert changed.members == () and changed.suspended == ("ID",)


@pytest.mark.parametrize("fields", [dict(members=()), dict(suspended=("A",)), dict(exits=(("A", None),)),
                                    dict(prices=(("UNKNOWN", 1),)),
                                    dict(actions=(Action(symbol="UNKNOWN", dividend=1),)),
                                    dict(prices=(("A", 1),), capacity=(("A", 1),))])
def test_rejects_prebound_state_unmapped_inputs_and_conflicting_capacity(fields):
    history = SecurityHistory([fact("ID", "ticker", "A"), fact("ID", "suspended", True)])
    with pytest.raises(ValueError):
        list(with_history([event(2, **fields)], history))


def test_later_ambiguous_identity_only_fails_when_consumed():
    history = SecurityHistory([fact("ID", "ticker", "A"), fact("OTHER", "ticker", "A", 3)])
    stream = with_history([event(2, prices=(("A", 1),)), event(3)], history)
    assert next(stream).prices == (("ID", 1),)
    with pytest.raises(ValueError, match="multiple active"):
        next(stream)


def test_djia_survivor_subset_binds_both_prints_on_effective_date():
    quotes = (("AAPL", USD), ("AMZN", USD), ("MSFT", USD))
    raw = [event(day, kind, month=2, prices=quotes) for day in (23, 26) for kind in ("open", "close")]
    bound = list(with_history(raw, djia_sample()))
    assert [t.members for t in bound] == [("AAPL", "MSFT")]*2+[("AAPL", "AMZN", "MSFT")]*2
    assert [t.model_copy(update=dict(members=None)) for t in bound] == raw


def test_cli_binds_snapshot_identities_before_taking_any_orders(tmp_path):
    from qfe_infra.paper.account import Account
    from qfe_infra.paper.manage import _operate, _parser

    data = tmp_path/"quotes.jsonl"
    raw = event(2, prices=(("AMZN", 200*USD),)).model_copy(update={"seq": 1})
    data.write_text(raw.model_dump_json()+"\n")
    a = Account.create(tmp_path, "sample", clock="replay")
    cmd = ["--root", str(tmp_path), "--account", "sample", "advance", "--input", str(data), "--djia-sample"]
    assert _operate(_parser().parse_args(cmd))["accepted"] == 1
    assert a.status().members == ("AAPL", "MSFT")
