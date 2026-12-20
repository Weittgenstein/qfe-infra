from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from examples import public_surveys as survey


def archive(**files):
    raw = BytesIO()
    with ZipFile(raw, "w") as output:
        for name, content in files.items():
            output.writestr(name, content)
    return raw.getvalue()


def scf():
    rows = ["YY1,Y1,WGT,ASSET,DEBT,NETWORTH,HEQUITY,HDEBT"]
    for i in range(1, 6):
        rows.extend([f"1,1{i},{i},100,25,75,1,1", f"2,2{i},2,0,0,0,0,0"])
    return "\n".join(rows)


FILING = """ACCESSION_NUMBER\tFILING_DATE\tPERIODOFREPORT\tSUBMISSIONTYPE\tCIK
A\t02-OCT-2023\t30-SEP-2023\t13F-HR\t000001
B\t10-OCT-2023\t30-SEP-2023\t13F-HR/A\t000001
C\t10-OCT-2023\t30-JUN-2023\t13F-NT\t000002
"""
TOTALS = "ACCESSION_NUMBER\tTABLEENTRYTOTAL\tTABLEVALUETOTAL\nA\t2\t90\nB\t3\t45\n"
LINES = "ACCESSION_NUMBER\tINFOTABLE_SK\tVALUE\nA\t1\t40\nA\t2\t50\nB\t1\t43\n"


def sec(filing=FILING, lines=LINES):
    return archive(**{"SUBMISSION.tsv": filing, "SUMMARYPAGE.tsv": TOTALS, "INFOTABLE.tsv": lines})


def test_offline_audit_and_local_cutoff(tmp_path, monkeypatch, capsys):
    for url, data in ((survey.SEC, sec()), (survey.SCF, archive(**{"SCFP2022.csv": scf()}))):
        path = tmp_path / url.rsplit("/", 1)[1]
        path.write_bytes(data)
        digest = sha256(data).hexdigest()
        monkeypatch.setitem(survey.PINS, url, digest)
        meta = dict(url=url, last_modified="Tue, 12 Mar 2024 16:30:14 GMT",
                    ingested_at="2026-12-15T06:00Z", sha256=digest, bytes=len(data))
        path.with_suffix(".zip.json").write_text(json.dumps(meta))
    monkeypatch.setattr(survey, "build_opener", lambda *_: pytest.fail("Unexpected request"))
    survey.main(["--root", str(tmp_path), "--output-dir", str(tmp_path),
                 "--as-of", "2026-12-15T06:00Z", "--fetch-missing"])
    report = json.loads(Path(capsys.readouterr().out.strip()).read_text())
    scf_data, filings = report["scf_2022"], report["form13f_2023q4"]
    # Independently average the five ratios. Pooled weights give a different answer here.
    assert scf_data["weighted_means"]["NETWORTH"] == pytest.approx(
        sum(75*i/(i+2) for i in range(1, 6))/5)
    assert scf_data["households"] == 2
    assert filings["submissions"] == 3 and filings["holdings_reports"] == 2
    assert filings["holding_lines"] == 3 and filings["amended_reports"] == 1
    assert filings["row_mismatches"] == filings["dollar_mismatches"] == filings["mismatched_reports"] == 1
    with pytest.raises(ValueError, match="unavailable"):
        survey.read(tmp_path, survey.SCF, "2026-12-15T05:59Z")
    path.write_bytes(data + b"!")
    with pytest.raises(ValueError, match="identity"):
        survey.read(tmp_path, survey.SCF, "2026-12-15T06:00Z")


def test_download_is_pinned_and_contact_stays_at_sec(tmp_path, monkeypatch):
    contact = "researcher@example.invalid"
    monkeypatch.setenv("SEC_USER_AGENT", contact)
    original = b"fixed"
    for url in (survey.SCF, survey.SEC):
        monkeypatch.setitem(survey.PINS, url, sha256(original).hexdigest())

    class Client:
        def open(self, request, timeout):
            expected = contact if request.full_url == survey.SEC else (
                f"qfe-infra/{survey.__version__} (public economic data research)"
            )
            assert request.get_header("User-agent") == expected
            body = BytesIO(original if request.full_url == survey.SCF else b"revision")
            body.headers = {"Last-Modified": "Tue, 12 Mar 2024 16:30:14 GMT"}
            return body

    monkeypatch.setattr(survey, "build_opener", lambda *_: Client())
    with pytest.raises(ValueError, match="Unexpected edition"):
        survey.fetch_missing(tmp_path)
    assert (tmp_path / "scfp2022excel.zip").read_bytes() == original
    assert not (tmp_path / "2023q4_form13f.zip").exists()
    assert contact not in (tmp_path / "scfp2022excel.zip.json").read_text()


@pytest.mark.parametrize("old,new", [("1,11,1", "1,12,1"), ("1,11,1", "1,11,0"), ("100,25,75", "100,25,74")])
def test_bad_scf(old, new):
    with ZipFile(BytesIO(archive(**{"SCFP2022.csv": scf().replace(old, new)}))) as sample:
        with pytest.raises(ValueError, match="SCF"):
            survey.households(sample)


@pytest.mark.parametrize("data", [
    sec(filing=FILING.replace("30-SEP-2023", "30-DEC-2023")),
    sec(lines=LINES + "A\t2\t50\n"),
    sec(lines=LINES + "C\t9\t80\n"),
])
def test_bad_13f(data):
    with ZipFile(BytesIO(data)) as sample:
        with pytest.raises(ValueError, match="13F"):
            survey.filings(sample)
