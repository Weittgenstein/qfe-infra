from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from examples import issuer_accounts
from qfe_infra.corporate import filings
from qfe_infra.corporate.accounting import snapshot

START, ENDS = filings.calendar("AMZN", 2021)
CFO = "NetCashProvidedByUsedInOperatingActivities"


def fact(q, value, *, direct=False, instant=False, **overrides):
    record = dict(fy=2021, fp=("Q1", "Q2", "Q3", "FY")[q-1], accn=f"id{q}", end=str(ENDS[q-1]),
                  form="10-K" if q == 4 else "10-Q", filed=str(ENDS[q-1] + timedelta(days=10)), val=value)
    if not instant:
        record["start"] = str(ENDS[q-2] + timedelta(days=1) if direct else START)
    return dict(record, **overrides)


def archive(path, tags, cik=1018724):
    path.mkdir(parents=True, exist_ok=True)
    concepts = {tag: dict(units=dict(USD=facts, EUR=[fact(1, 12345)])) for tag, facts in tags.items()}
    data = json.dumps(dict(cik=cik, facts={"us-gaap": concepts})).encode()
    (path / "response.json").write_bytes(data)
    meta = dict(provider="sec", params=dict(cik=str(cik)), ingested_at="2026-01-01T00:00Z",
                sha256=sha256(data).hexdigest())
    (path / "manifest.json").write_text(json.dumps(meta))
    return path


def load(path, **options):
    return filings.fiscal_disclosures(path, "AMZN", 2021, START, ENDS, **options)


def test_single_quarter_requires_both_clocks_and_comparable_context(tmp_path):
    path = archive(tmp_path, {CFO: [fact(1, 5), fact(2, 13), fact(2, 8, direct=True),
                                  fact(2, 666, start="2020-07-01"), fact(2, 777, fy=2022)],
                              "Assets": [fact(2, 100, instant=True), fact(2, 111)],
                              "PaymentsToAcquirePropertyPlantAndEquipment": [fact(1, 0)]})
    clock = {"id1": "2021-08-01T10:00Z", "id2": "2021-07-11T10:00Z"}
    records = load(path, available=clock)
    rows = [d.account for d in records]
    assert rows[0].capex == 0 and rows[1].capex is None
    assert rows[1].assets == 100 and rows[1].operating_cash_flow == 8
    assert rows[1].published_at == pd.Timestamp("2021-07-11T04:00Z")
    assert rows[1].known_at == pd.Timestamp(clock["id1"])
    assert snapshot(rows, "2021-08-01T09:59Z") == []
    assert snapshot(rows, clock["id1"]) == rows
    detail = records[1].fields["operating_cash_flow"]
    assert detail["status"] == "checked" and detail["prior_accession"] == "id1"
    assert detail["differences"] == [8] and len(detail["facts"]) == 2
    assert records[1].source["unit"] == "USD" and records[1].source["cik"] == 1018724
    assert all(d.account.known_at.year == 2026 for d in load(path, local=True))
    with pytest.raises(ValueError, match="clock"):
        load(path, available=clock, local=True)


def test_no_subtraction_across_tags_or_nonadjacent_ytd(tmp_path):
    alternate = "RevenueFromContractWithCustomerExcludingAssessedTax"
    records = load(archive(tmp_path, {"Revenues": [fact(1, 10)], alternate: [fact(2, 25)],
                                      CFO: [fact(1, 1), fact(3, 17), fact(4, 30)]}))
    assert records[1].account.revenue is None
    assert records[1].fields["revenue"]["status"] == "no_comparable_prior"
    assert records[2].account.operating_cash_flow is None
    assert records[3].account.operating_cash_flow == 13
    assert records[3].fields["operating_cash_flow"]["status"] == "difference"


def test_conflicts_isolate_the_field_not_the_fiscal_year(tmp_path):
    path = archive(tmp_path, {CFO: [fact(1, 5), fact(2, 13), fact(2, 7, direct=True), fact(3, 20)],
                              "Revenues": [fact(1, 6), fact(2, 18)],
                              "RevenueFromContractWithCustomerExcludingAssessedTax": [fact(2, 19)],
                              "NetIncomeLoss": [fact(2, 4, direct=True)],
                              "PaymentsToAcquirePropertyPlantAndEquipment": [fact(2, -1, direct=True)]})
    records = load(path)
    early = filings.audit(records, "2021-06-30T23:59Z")
    assert early == filings.audit(records[:1], early["as_of"])
    assert early["coverage"]["AMZN"]["revenue"] == 1
    assert records[1].account.net_income == 4
    assert records[1].account.operating_cash_flow is records[1].account.revenue is None
    assert records[1].fields["capex"]["status"] == "invalid_sign"
    assert records[2].account.operating_cash_flow == 7
    assert len(records[1].fields["revenue"]["facts"]) == 2
    assert records[1].fields["operating_cash_flow"]["differences"] == [8]
    assert records[1].fields["operating_cash_flow"]["status"] == "conflict"


def test_late_amendment_preserves_quarterly_derivations_and_flags_annual_difference(tmp_path):
    facts = [fact(q, total) for q, total in enumerate([1, 4, 8, 14], 1)]
    path = archive(tmp_path, {CFO: facts})
    early = filings.audit(load(path), "2022-01-20T00:00Z")
    facts.append(fact(1, 2, accn="correction", form="10-Q/A", filed="2022-02-01"))
    records = load(archive(tmp_path, {CFO: facts}))
    assert early == filings.audit(records, early["as_of"])
    late = filings.audit(records, "2022-03-01T00:00Z")
    check = lambda report: next(d for d in report["annual"] if d["field"] == "operating_cash_flow")
    assert check(early)["residual"] == 0 and check(early)["status"] == "matched"
    assert check(late)["residual"] == 1 and check(late)["status"] == "conflict"
    assert check(late)["accessions"] == ["correction", "id2", "id3", "id4"]
    assert records[1].fields["operating_cash_flow"]["prior_accession"] == "id1"


@pytest.mark.parametrize("amendment", ["A", "Z"])
@pytest.mark.parametrize("delayed", ["amendment", "quarter"])
def test_same_day_amendment_uses_fiscal_order_and_both_receipts(tmp_path, amendment, delayed):
    # The original Q1 amount disagrees with the Q2 flow. The same-day
    # revision reconciles it. Neither row order nor accession order is a clock.
    day = "2021-07-10"
    path = archive(tmp_path, {CFO: [fact(2, 30), fact(1, 10),
                                    fact(1, 15, accn=amendment, form="10-Q/A", filed=day)],
                              "NetIncomeLoss": [fact(1, 10), fact(2, 30), fact(2, 15, direct=True),
                                                fact(1, 15, accn=amendment, form="10-Q/A", filed=day)]})
    early, late = "2021-07-11T07:00Z", "2021-07-12T09:00Z"
    receipts = {"id1": "2021-04-11T09:00Z", amendment: late if delayed == "amendment" else early,
                "id2": late if delayed == "quarter" else early}
    original, update, quarter = load(path, available=receipts)
    assert quarter.account.operating_cash_flow == quarter.account.net_income == 15
    assert quarter.fields["operating_cash_flow"]["prior_accession"] == amendment
    assert quarter.fields["net_income"]["status"] == "checked"
    assert quarter.account.known_at == pd.Timestamp(late)
    rows = [d.account for d in (original, update, quarter)]
    assert snapshot(rows, "2021-07-10T23:59Z") == [original.account]
    assert snapshot(rows, early) == [original.account if delayed == "amendment" else update.account]
    assert snapshot(rows, late) == [update.account, quarter.account]
    assert load(path)[-1].account.known_at == pd.Timestamp("2021-07-11T04:00Z")
    assert load(path, local=True)[-1].account.known_at == pd.Timestamp("2026-01-01T00:00Z")


def test_same_day_versions_of_one_quarter_are_ambiguous(tmp_path):
    path = archive(tmp_path, {CFO: [fact(1, 10), fact(1, 15, accn="second", form="10-Q/A")]})
    with pytest.raises(ValueError, match="Ambiguous same-day"):
        load(path)


def test_consolidated_equity_and_declared_debt_scope(tmp_path):
    facts = {tag: [fact(1, value, instant=True)] for tag, value in {
        "Assets": 100, "Liabilities": 70, "StockholdersEquity": 25,
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": 30,
        "CommercialPaper": 5, "LongTermDebtCurrent": 9}.items()}
    records = load(archive(tmp_path, facts))
    assert records[0].account.short_debt == 14 and records[0].fields["short_debt"]["status"] == "proxy"
    assert filings.audit(records, "2021-07-01T00:00Z")["checks"][0]["residuals"]["balance_sheet"] == 0
    del facts["CommercialPaper"]
    assert load(archive(tmp_path, facts))[0].account.short_debt is None


def test_wrong_issuer_ambiguous_metadata_and_invalid_usd(tmp_path):
    with pytest.raises(ValueError, match="issuer"):
        load(archive(tmp_path, {}, cik=1))
    with pytest.raises(ValueError, match="whole USD"):
        load(archive(tmp_path, {CFO: [fact(1, 2.5)]}))
    with pytest.raises(ValueError, match="Inconsistent filing identity"):
        load(archive(tmp_path, {CFO: [fact(1, 1), fact(2, 2, accn="id1")]}))
    with pytest.raises(ValueError, match="Missing SEC"):
        filings.history(tmp_path)
    for suffix in ("a", "b"):
        archive(tmp_path / "105" / f"sec-{suffix}", {CFO: [fact(1, 1)]})
    with pytest.raises(ValueError, match="Ambiguous"):
        filings.history(tmp_path)


def test_local_cli_excludes_later_accessions_and_verifies_archive(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(filings, "ISSUERS", {"AMZN": 1018724})
    path = archive(tmp_path / "105" / "sec-demo", {CFO: [fact(1, 1), fact(2, 2)]})
    assert [r.operating_cash_flow for r in filings.history(tmp_path)] == [1, 1]
    monkeypatch.setattr(sys, "argv", ["issuer_accounts", "--output-dir", str(tmp_path / "out"),
                                     "--sec-root", str(tmp_path), "--as-of", "2021-05-01T00:00Z"])
    issuer_accounts.main()
    report = Path(capsys.readouterr().out.strip())
    result = json.loads(report.read_text())["sec"]
    data = (report.parent / "filings.json").read_bytes()
    assert sha256(data).hexdigest() == result["filings_sha256"]
    assert [r["source"]["accession"] for r in json.loads(data)] == ["id1"]
    (path / "response.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        filings.history(tmp_path)
