from dataclasses import replace
from datetime import date
from hashlib import sha256
import json
import sys

import pandas as pd
import pytest

from examples import expand_public as public
from qfe_infra.datasets.macro import Observation
from qfe_infra.fundamentals import Statement, read_statements


def save(path, provider, params, payload):
    path.mkdir(parents=True)
    data = json.dumps(payload).encode()
    meta = dict(provider=provider, params=params, ingested_at="2026-01-02T00:00Z",
                sha256=sha256(data).hexdigest())
    (path / "response.json").write_bytes(data)
    (path / "manifest.json").write_text(json.dumps(meta))


def test_dry_run_default_budget_and_ambiguous_cache(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(public, "archive", lambda *a: calls.append(a))
    monkeypatch.setattr(sys, "argv", ["expand_public", "--root", str(tmp_path), "--dry-run"])
    public.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["requests"] == 18 and not calls and not list(tmp_path.iterdir())
    sys.argv.pop()
    with pytest.raises(ValueError, match="budget"):
        public.main()
    assert not calls
    item = next(job for job in public.requests() if job[0] == "DGS2")
    public.acquire(tmp_path, [item], 1)
    assert len(calls) == 1 and calls[0][1:] == item[1:]
    _, provider, params = item
    target = tmp_path / "economic" / "fred-full"
    save(tmp_path / "105" / "fred-small", provider, dict(params, observation_end="2023-01-01"), {})
    save(target, provider, params, {})
    assert public.locate(tmp_path)[0] == {"DGS2": target}
    save(tmp_path / "expansion" / "macro_sec" / "fred-second", provider, params, {})
    with pytest.raises(ValueError, match="Ambiguous"):
        public.locate(tmp_path)
    (target / "response.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="provenance"):
        public.locate(tmp_path)


def test_vintage_prefix_and_explicit_missing_values():
    old = Observation("X", date(2021, 1, 1), 5, "percent", None, "2021-02-01T00:00Z",
                      "2026-01-01T00:00Z", "first", "test", "2024-01-01T00:00Z")
    later = replace(old, value=8, available=old.valid_until, valid_until=None, revision="new")
    missing = replace(later, period=date(2023, 12, 1), value=None)
    assert public.macro_audit([missing, later, old]) == dict(versions=3, periods=2, early=1,
                                                           final=2, missing_final=1, changed=1)
    with pytest.raises(ValueError, match="inconsistent"):
        public.macro_audit([old, replace(old, available="2022-08-03T00:00Z"), later])


def test_fiscal_calendar_and_annual_check():
    start, ends = public.calendar("AAPL", 2023)
    assert start == date(2022, 9, 25) and ends[0] == date(2022, 12, 31)
    assert ends[-1] == date(2023, 9, 30) and public.calendar("MSFT", 2023)[1][-1] == date(2023, 6, 30)
    rows = [Statement("AAPL", str(i), 2023, i, day, str(day)+"T22:00Z", str(day)+"T22:00Z", net_income=2)
            for i, day in enumerate(ends, 1)]
    trace = [dict(accession=str(i), ytd={"net_income": str(2*i), "revenue": "30"}) for i in range(1, 5)]
    assert public.checked_flows(rows, trace) == ["net_income"]
    with pytest.raises(ValueError, match="mismatch"):
        public.checked_flows(rows[:3]+[replace(rows[3], net_income=3)], trace)
    with pytest.raises(ValueError, match="four"):
        public.checked_flows(rows[:3], trace)


def test_offline_outputs_and_quarantined_fiscal_years(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(public, "UNITS", {"UNRATE": "SA percent"})
    monkeypatch.setattr(public, "ISSUERS", {"AMZN": 1018724})
    _, _, params = next(public.requests())
    save(tmp_path / "economic" / "fred-x", "fred", params,
         dict(output_type=1, count=1, observations=[dict(date="2022-08-01", value="2",
             realtime_start="2022-09-02", realtime_end="2025-03-31")]))
    ends = public.calendar("AMZN", 2022)[1]
    facts = [dict(fy=2022, fp=fp, accn=fp, start="2022-01-01", end=str(day), filed=str(day),
                  val=i*100, form="10-K" if fp == "FY" else "10-Q")
             for i, (day, fp) in enumerate(zip(ends, ("Q1", "Q2", "Q3", "FY")), 1)]
    payload = dict(cik=1018724, facts={"us-gaap": {"NetIncomeLoss": {"units": {"USD": facts}}}})
    save(tmp_path / "105" / "sec-x", "sec", {"cik": "1018724"}, payload)
    paths, missing = public.locate(tmp_path)
    assert not missing
    report = public.audit(tmp_path, paths, tmp_path / "out")
    summary = json.loads(report.read_text())
    assert summary["rejected_years"] == 4 and summary["statements"] == 4
    assert len(pd.read_parquet(report.parent / "vintages.parquet")) == 1
    assert [s.net_income for s in read_statements(report.parent / "statements.csv")] == [100]*4
    for filename, digest in summary["files"].items():
        assert sha256((report.parent / filename).read_bytes()).hexdigest() == digest
    bad = tmp_path / "other" / "sec-wrong"
    save(bad, "sec", {"cik": "1018724"}, dict(payload, cik=1))
    with pytest.raises(ValueError, match="issuer"):
        public.audit(tmp_path, dict(paths, AMZN=bad), tmp_path / "out")
