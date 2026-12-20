"""End-to-end controls with synthetic decimals, dated members and actual reattachments."""
from dataclasses import replace
from datetime import date
from decimal import Decimal
import csv
import json

import pytest

from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.paper import study
from qfe_infra.paper.account import Account


def snapshot(root):
    class Fixture:
        def query(self, **kwargs):
            return {"AAA": [(date(2024, 1, d), opening, 22, 5, close, volume, "batch",
                             "America/New_York", "USD", cash, ratio)
                            for d, opening, close, volume, cash, ratio in [
                                (2, 10, "10.005", 100, 0, 1),
                                (3, "10.000000000001", 11, 20, 0, 1),
                                (4, 5, 6, 10, ".125", 2),
                                (5, 6, 7, 0, 0, 1)]]}
    return export_snapshot(Fixture(), root, vendor="TEST", exchange="XNAS", tickers=["AAA"],
                           start=date(2024, 1, 2), end=date(2024, 1, 5), include_actions=True)


def test_exact_research_daily_paper_and_restarted_ledger(tmp_path):
    path = study.study(snapshot(tmp_path), tmp_path)
    comparison = json.loads(path.read_text())
    report = comparison["cases"]["fixed"]
    assert report["sessions"] == 4 and report["orders"] == report["fills"] == 1
    assert report["exact_paper_match"] and max(report["max_error_usd"].values()) < 1e-8
    assert report["clean"]["economics_sha256"] == report["recovered"]["economics_sha256"]
    assert report["recovered"]["retries"] == 1
    assert report["actions"] == 1 and report["positions"] == {"AAA": 14}
    assert Decimal(report["dividends"]) == Decimal(".875")
    assert Decimal(report["cash"]) == Decimal("99929.864999999993")
    assert Decimal(report["nav"]) == Decimal("100027.864999999993")
    assert Account(path.parent/"fixed"/"restart", "study",
                   expected_checksum=report["recovered"]["checksum"]).status().stopped
    with (path.parent/"fixed"/"ledger.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 4 and all(Decimal(row["cash"]) == Decimal(row["paper_cash"]) for row in ledger)


def test_member_joins_at_second_close_and_split_cancels_first_order(tmp_path):
    stamp = "2024-01-01T16:00Z"
    h = SecurityHistory([Fact("AAA", "ticker", "AAA", date(2024, 1, 2), stamp, stamp, "fixture", "1"),
                         Fact("AAA", "member", True, date(2024, 1, 3), stamp, stamp, "fixture", "1")])
    result = study.compare(snapshot(tmp_path), tmp_path/"dated", history=h)
    assert result["orders"] == 2 and result["fills"] == 1
    assert result["positions"] == {"AAA": 7} and Decimal(result["dividends"]) == 0
    assert result["recovered"]["retries"] == 2 and result["history_sha256"]


def test_even_intermediate_one_atom_research_error_fails(tmp_path, monkeypatch):
    source = snapshot(tmp_path)
    original = study.reference(source)
    changed = replace(original[1], cash=original[1].cash+Decimal("1e-12"))
    monkeypatch.setattr(study, "reference", lambda *a, **k: (original[0], changed, *original[2:]))
    with pytest.raises(ValueError, match="Exact paper"):
        study.study(source, tmp_path)
    assert not list(tmp_path.glob("*/comparison.json"))


def test_daily_failure_cannot_be_masked_by_terminal_parity(tmp_path, monkeypatch):
    original = study._daily

    def corrupt(*args):
        daily, ledger = original(*args)
        daily.equity.loc[ledger.index[1], "cash"] += 0.01
        return daily, ledger

    monkeypatch.setattr(study, "_daily", corrupt)
    with pytest.raises(ValueError, match="Backtest cash"):
        study.study(snapshot(tmp_path), tmp_path)
