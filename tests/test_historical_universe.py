"""Historical equity universes. Only local synthetic bars appear in these tests."""
from dataclasses import asdict
from datetime import date
import json

import pandas as pd
import pytest

from examples.historical_universe import main
from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.universe import MarketPanel
from qfe_infra.universe.historical import audit_universe, djia_sample, historical_universe
from qfe_infra.universe.membership import universe_masks


DAYS = [2, 3, 4, 5, 8, 9, 10]


def day(n):
    return date(2024, 1, n)


def fact(uid, field, value, effective=2, published=1, received=None):
    arrival = received if received is not None else published
    return Fact(uid, field, value, day(effective), f"{day(published)}T15:00:00Z",
                f"{day(arrival)}T20:00:00Z", "fixture", f"revision-{published}")


def snapshot(tmp_path, quotes, *, splits=None, no_volume=()):
    pytest.importorskip("exchange_calendars")

    class Store:
        def query(self, **kwargs):
            records = {}
            for ticker, prices in quotes.items():
                bars = []
                for n, price in zip(DAYS, prices, strict=True):
                    if price is None:
                        continue
                    cash, split = (splits or {}).get((ticker, n), (0, 1))
                    volume = 0 if (ticker, n) in no_volume else 100
                    bars.append((day(n), price, price, price, price, volume, "batch",
                                 "America/New_York", "USD", cash, split))
                records[ticker] = bars
            return records

    return export_snapshot(Store(), tmp_path, vendor="FIXTURE", exchange="XNAS",
                           tickers=quotes, start=day(2), end=day(10), include_actions=True)


def test_stable_identity_returns_survive_rename_not_ticker_reuse(tmp_path):
    path = snapshot(tmp_path, {"OLD": [100, 101, 300, 310, 320, 330, 340],
                               "NEW": [400, 405, 50, 51, 52, 53, 54]},
                    splits={("NEW", 4): (1, 2)})
    facts = [
        fact("EQ1", "ticker", "OLD"), fact("EQ1", "member", True), fact("EQ1", "shares", 100),
        fact("EQ1", "ticker", "NEW", 4), fact("EQ2", "ticker", "OLD", 4),
        fact("EQ2", "member", True, 4), fact("EQ1", "delisting", None, 8, 8),
        fact("EQ1", "delisting", 0, 8, 9), fact("EQ1", "member", True, 9, 9),
        fact("EQ3", "ticker", "NEW", 9), fact("EQ3", "member", True, 9),
    ]
    history = SecurityHistory(reversed(facts))
    panel = historical_universe(path, history, min_history=2)
    assert panel.symbols == ("EQ1", "EQ2", "EQ3")
    assert panel.eligible_symbols(day(4)) == ("EQ1",)
    changed = panel.cross_section(day(4))
    assert changed.loc["EQ1", "close"] == 50
    assert changed.loc["EQ1", "returns"] == 0
    assert changed.loc["EQ1", "shares_outstanding"] == 200
    assert changed.loc["EQ2", "close"] == 300
    assert pd.isna(changed.loc["EQ2", "returns"])
    assert panel.eligible_symbols(day(8)) == ("EQ1", "EQ2")
    assert panel.eligible_symbols(day(9)) == ("EQ2",)
    assert panel.eligible_symbols(day(10)) == ("EQ2", "EQ3")
    terminal = panel.cross_section(day(9))
    assert terminal.loc["EQ1", "delisted"] and not terminal.loc["EQ1", "observed"]
    assert pd.isna(terminal.loc["EQ1", "delisting_proceeds"])
    assert terminal.loc["EQ3", "close"] == 53 and pd.isna(terminal.loc["EQ3", "returns"])
    assert panel.cross_section(day(10)).loc["EQ1", "delisting_proceeds"] == 0
    assert audit_universe(panel, as_of=day(9))["unknown_proceeds"] == ["EQ1"]
    summary = audit_universe(panel, as_of=day(10))
    assert summary["unknown_proceeds"] == [] and summary["zero_proceeds"] == ["EQ1"]
    assert summary["ticker_changes"] == 1
    assert summary["bars"] == dict(total=14, assigned=12, unassigned=2)
    assert summary["membership_changes"] == [
        dict(day="2024-01-04", added=["EQ2"], removed=[]),
        dict(day="2024-01-09", added=["EQ3"], removed=["EQ1"]),
    ]


def test_membership_corrections_order_by_effective_then_publication(tmp_path):
    path = snapshot(tmp_path, {"AAA": [50]*7})
    facts = [fact("ID", "ticker", "AAA"), fact("ID", "member", True, 2, 1, 2),
             fact("ID", "member", False, 2, 3), fact("ID", "member", True, 5, 3),
             fact("ID", "member", False, 2, 5, 8), fact("ID", "suspended", True, 5, 4),
             fact("ID", "suspended", False, 5, 5, 8)]
    history = SecurityHistory(facts)
    panel = historical_universe(path, history)
    known = [False, True, True, True, True, True, True]
    expected = [False, True, False, True, True, True, True]
    halted = [False, False, False, True, True, False, False]
    rows = panel.to_long(as_of=day(10))
    assert rows.membership_known.tolist() == known
    assert rows.member.tolist() == expected
    assert rows.suspended.tolist() == halted
    assert rows.eligible.tolist() == [False, True, False, False, False, True, True]
    at_open = universe_masks(panel.history("observed", as_of=day(10)), history.changes(), at_open=True)
    assert at_open[0]["ID"].tolist() == expected and at_open[1]["ID"].tolist() == halted
    assert [history.as_of(day(n))["ID"]["member"] for n in DAYS] == expected
    report = audit_universe(panel, as_of=day(10))
    assert report["unknown_membership_days"] == 1
    assert report["member_day_breakdown"]["suspended"] == 2
    states = list(history.versions(map(day, DAYS)))
    assert states[3]["ID"]["suspended"].revision == "revision-4"
    assert states[-1]["ID"]["suspended"].revision == "revision-5"
    states[-1]["ID"].clear()
    assert "member" in states[-2]["ID"] and history.as_of(day(10))["ID"]["member"]


def test_missing_data_never_implies_suspension_membership_or_exit(tmp_path):
    path = snapshot(tmp_path, {"AAA": [11, 11, None, 11, 11, 11, 11], "BBB": [50]*7},
                    no_volume=[("AAA", 9)])
    history = SecurityHistory([
        fact("ID1", "ticker", "AAA"), fact("ID1", "member", True),
        fact("ID2", "member", True), fact("ID3", "ticker", "MISSING"),
        fact("ID3", "member", True), fact("ID4", "ticker", "BBB"),
    ])
    panel = historical_universe(path, history, min_history=2)
    assert panel.eligible_symbols(day(5)) == ()
    row = panel.cross_section(day(4)).loc["ID1"]
    assert row.member and not row.observed and not row.delisted and not row.suspended
    assert pd.isna(panel.cross_section(day(5)).loc["ID1", "returns"])
    audit = audit_universe(panel, as_of=day(10))
    assert audit["member_days"] == 21 and audit["unknown_membership_days"] == 7
    assert audit["member_days_without_suspension_record"] == 21
    assert audit["identities_without_bars"] == ["ID2", "ID3"]
    assert audit["member_day_breakdown"] == dict(unknown_ticker=7, missing_bar=8, zero_volume=1,
                                                 insufficient_history=2, eligible=3, suspended=0)


def test_cutoff_excludes_late_revisions_future_identities_and_prices(tmp_path):
    path = snapshot(tmp_path, {"AAA": [10]*7})
    revised_path = snapshot(tmp_path, {"AAA": [10]*4+[90]*3, "BBB": [None]*4+[99]*3})
    initial = [fact("ID", "ticker", "AAA"), fact("ID", "member", True)]
    late = [fact("ID", "member", False, 2, 3, 5), fact("ID", "ticker", "BBB", 2, 4, 8),
            fact("NEW", "member", True, 2, 5)]
    before = historical_universe(path, SecurityHistory(initial))
    after = historical_universe(revised_path, SecurityHistory(initial+late))
    cutoff = historical_universe(revised_path, SecurityHistory(initial+late), as_of=day(5))
    pd.testing.assert_frame_equal(before.to_long(as_of=day(5)), cutoff.to_long(as_of=day(5)))
    assert before.metadata["security_history"] == cutoff.metadata["security_history"]
    for panel in (after, cutoff):
        assert audit_universe(panel, as_of=day(5)) == audit_universe(before, as_of=day(5))
    assert after.eligible_symbols(day(5)) == ("ID",)
    assert after.eligible_symbols(day(8)) == ()
    assert after.cross_section(day(8)).loc["ID", "close"] == 90
    assert after.cross_section(day(9)).loc["ID", "close"] == 99
    assert not after.cross_section(day(5)).loc["NEW", "identity_known"]


def test_late_ticker_disclosure_never_backfills_old_bars(tmp_path):
    path = snapshot(tmp_path, {"AAA": [42]*7})
    initial = [fact("ID", "member", True)]
    missing = historical_universe(path, SecurityHistory(initial))
    corrected = historical_universe(path, SecurityHistory(initial+[fact("ID", "ticker", "AAA", 2, 1, 4)]))
    pd.testing.assert_frame_equal(missing.to_long(as_of=day(4)), corrected.to_long(as_of=day(4)))
    assert corrected.eligible_symbols(day(5)) == ("ID",)
    assert pd.isna(corrected.cross_section(day(5)).loc["ID", "returns"])
    assert audit_universe(corrected, as_of=day(5))["bars"]["unassigned"] == 3


def test_invalid_or_ambiguous_mappings_fail_closed(tmp_path):
    path = snapshot(tmp_path, {"AAA": [1]*7})
    ticker = fact("ID", "ticker", "AAA")
    with pytest.raises(ValueError, match="boolean"):
        fact("ID", "suspended", 1)
    with pytest.raises(ValueError, match="Ambiguous"):
        SecurityHistory([ticker, ticker])
    conflict = SecurityHistory([ticker, fact("NEXT", "ticker", "AAA", 9)])
    assert historical_universe(path, conflict, as_of=day(8)).symbols == ("ID",)
    with pytest.raises(ValueError, match="multiple active"):
        historical_universe(path, conflict)
    with pytest.raises(ValueError, match="increasing"):
        list(conflict.versions([day(3), day(2)]))
    with pytest.raises(ValueError, match="coverage"):
        historical_universe(path, SecurityHistory([ticker], coverage=(day(2), day(9))))
    with pytest.raises(ValueError, match="session"):
        historical_universe(path, SecurityHistory([ticker]), as_of=day(7))
    with pytest.raises(ValueError, match="No known"):
        historical_universe(path, SecurityHistory([fact("ID", "ticker", "AAA", 20)]))
    with pytest.raises(ValueError, match="historical universe"):
        audit_universe(MarketPanel.from_snapshot(path), as_of=day(3))
    (path / "AAA.csv").write_text((path / "AAA.csv").read_text()+"\n")
    with pytest.raises(ValueError, match="checksum"):
        historical_universe(path, SecurityHistory([ticker]))


def test_djia_subset_limits_coverage_and_activates_announcement_on_effective_date():
    h = djia_sample()
    for d in ("2022-01-03", "2024-02-20", "2024-02-23"):
        assert {s for s, record in h.as_of(d).items() if record["member"]} == {"MSFT", "AAPL"}
    assert h.as_of("2024-02-26")["AMZN"]["member"]
    assert h.as_of("2024-12-31")["AMZN"]["member"]
    with pytest.raises(ValueError, match="coverage"):
        h.as_of("2025-01-02")


def test_cli_reads_user_history_and_writes_new_report(tmp_path, capsys):
    path = snapshot(tmp_path, {"AAA": [50]*7})
    facts = [fact("ID", "ticker", "AAA"), fact("ID", "member", True)]
    source = tmp_path / "history.json"
    source.write_text(json.dumps([asdict(x) for x in facts], default=str))
    output = tmp_path / "results" / "report.json"
    args = ["--snapshot", str(path), "--history", str(source), "--as-of", "2024-01-04",
            "--min-history", "2", "--output", str(output)]
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text())
    assert report["audit"]["member_day_breakdown"]["eligible"] == 2
    assert report["scope"] == "user_supplied"
    with pytest.raises(FileExistsError):
        main(args)
