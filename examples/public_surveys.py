"""Audit fixed public SCF and Form 13F editions. Network access requires --fetch-missing."""
import argparse
from csv import QUOTE_NONE
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.request import Request, build_opener
from zipfile import ZipFile

import numpy as np
import pandas as pd

from qfe_infra import __version__
from qfe_infra._reports import save_tables
from qfe_infra.datasets.models import instant
from qfe_infra.datasets.providers.tiingo import NoRedirect
from qfe_infra.economics.survey_exposure import household_balances


SCF = "https://www.federalreserve.gov/econres/files/scfp2022excel.zip"
SEC = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets/2023q4_form13f.zip"
PINS = {
    SCF: "5f73e38bc9260cb0a4aa132fb62db460644c357a4f2a4ea3a6ba81e89c0115f4",
    SEC: "aaccf592ab3c329fbb02a8d99eb1ed59aaeb1d578c57676273fcb89a69bdd6c4",
}
KEY = "ACCESSION_NUMBER"


def fetch_missing(root):
    """One GET per missing archive. Reject changes in place, including revised dollar bases."""
    root.mkdir(parents=True, exist_ok=True)
    for url, expected in PINS.items():
        path = root / url.rsplit("/", 1)[1]
        manifest = path.with_suffix(".zip.json")
        if path.exists() != manifest.exists():
            raise ValueError(f"Incomplete archive for {path.name}")
        if path.exists():
            continue
        agent = f"qfe-infra/{__version__} (public economic data research)"
        if url == SEC:
            agent = os.environ.get("SEC_USER_AGENT", "")
            if "@" not in agent:
                raise ValueError("SEC_USER_AGENT with contact required")
        try:
            request = Request(url, headers={"User-Agent": agent, "Accept": "application/zip, */*"})
            with build_opener(NoRedirect()).open(request, timeout=90) as response:
                raw = response.read(100_000_001)
                stamp = response.headers["Last-Modified"]
        except Exception:
            raise ValueError(f"Failed public data request for {path.name}") from None
        if not stamp or sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected edition for {path.name}")
        meta = dict(url=url, bytes=len(raw), sha256=expected, last_modified=stamp,
                    ingested_at=datetime.now(timezone.utc).isoformat())
        with path.open("xb") as out:
            out.write(raw)
        with manifest.open("x", encoding="utf-8") as out:
            json.dump(meta, out, indent=2)


def read(root, url, as_of):
    path = root / url.rsplit("/", 1)[1]
    meta = json.loads(path.with_suffix(".zip.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or set(meta) != {"url", "bytes", "sha256", "ingested_at", "last_modified"}:
        raise ValueError("Unexpected archive metadata")
    received = instant(meta["ingested_at"])
    modified = instant(parsedate_to_datetime(meta["last_modified"]))
    if not modified <= received <= instant(as_of):
        raise ValueError("Edition unavailable by local cutoff")
    raw = path.read_bytes()
    if (meta["url"] != url or meta["bytes"] != len(raw) or meta["sha256"] != PINS[url]
            or sha256(raw).hexdigest() != PINS[url]):
        raise ValueError("Archive identity mismatch")
    return meta, ZipFile(BytesIO(raw))


def households(archive):
    fields = ["ASSET", "DEBT", "NETWORTH", "HEQUITY", "HDEBT"]
    frame, balance_error = household_balances(archive)
    replicate = frame.Y1 % 10
    # Survey weights can vary by implicate. Combine the five point estimates equally.
    estimates = pd.DataFrame.from_dict({
        i: np.average(group[fields], weights=group.WGT, axis=0)
        for i, group in frame.groupby(replicate)
    }, orient="index", columns=fields).rename_axis("implicate")
    return dict(households=int(frame.YY1.nunique()), rows=len(frame), dollars=2025,
                max_balance_error=balance_error, weighted_means=estimates.mean().to_dict()), estimates


def filings(archive):
    """Compare as-filed holding lines to their own summaries, keeping amendments separate."""
    def table(name, **options):
        return pd.read_csv(archive.open(name + ".tsv"), sep="\t", quoting=QUOTE_NONE,
                           keep_default_na=False, **options)

    reports = table("SUBMISSION", dtype=str).set_index(KEY)
    summaries = table("SUMMARYPAGE").set_index(KEY)
    for field in ("FILING_DATE", "PERIODOFREPORT"):
        reports[field] = pd.to_datetime(reports[field], format="%d-%b-%Y")
    if (not reports.index.is_unique or not summaries.index.is_unique
            or not reports.SUBMISSIONTYPE.isin(["13F-HR", "13F-HR/A", "13F-NT", "13F-NT/A"]).all()
            or not reports.FILING_DATE.between("2023-10-01", "2023-12-31").all()
            or not reports.PERIODOFREPORT.le(reports.FILING_DATE).all()
            or not summaries.index.isin(reports.index).all()):
        raise ValueError("Invalid 13F filing dates or keys")
    holdings = reports.loc[reports.SUBMISSIONTYPE.str.startswith("13F-HR")]
    # Chunk aggregation avoids materializing the multi-million-line positions file.
    parts, codes, line_ids = [], [], []
    for frame in table("INFOTABLE", usecols=[KEY, "INFOTABLE_SK", "VALUE"], chunksize=100_000):
        if (frame.VALUE.dtype.kind not in "iu" or (frame.VALUE < 0).any()
                or frame.INFOTABLE_SK.dtype.kind not in "iu"):
            raise ValueError("Expected integer line IDs and nonnegative whole dollars")
        codes.append(holdings.index.get_indexer(frame[KEY]))
        line_ids.append(frame.INFOTABLE_SK.to_numpy(copy=True))
        parts.append(frame.groupby(KEY).VALUE.agg(rows="size", dollars="sum"))
    if not pd.MultiIndex.from_arrays([np.concatenate(codes), np.concatenate(line_ids)]).is_unique:
        raise ValueError("Duplicate 13F holding line")
    totals = pd.concat(parts).groupby(level=0).sum()
    if (not totals.index.symmetric_difference(holdings.index).empty
            or not holdings.index.isin(summaries.index).all()):
        raise ValueError("Missing or orphaned 13F holding lines or summaries")
    check = holdings.join(summaries).join(totals)
    check["row_difference"] = check.rows - check.TABLEENTRYTOTAL
    check["dollar_difference"] = check.dollars - check.TABLEVALUETOTAL
    count, value = check.row_difference.ne(0), check.dollar_difference.ne(0)
    return dict(submissions=len(reports), filers=int(reports.CIK.nunique()),
                periods=int(reports.PERIODOFREPORT.nunique()), holdings_reports=len(check),
                amended_reports=int(check.SUBMISSIONTYPE.eq("13F-HR/A").sum()),
                holding_lines=int(check.rows.sum()), row_mismatches=int(count.sum()),
                dollar_mismatches=int(value.sum()), mismatched_reports=int((count | value).sum())), check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("market_data/expansion/survey"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/public_surveys"))
    parser.add_argument("--as-of", help="Local archive cutoff, with timezone")
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args(argv)
    try:
        cutoff = None if args.as_of is None else instant(args.as_of)
        if args.fetch_missing:
            fetch_missing(args.root)
        if cutoff is None:
            cutoff = instant(datetime.now(timezone.utc))
        summary = dict(as_of=cutoff.isoformat(), pandas=pd.__version__, numpy=np.__version__)
        tables = {}
        for name, url, audit in (("scf_2022", SCF, households), ("form13f_2023q4", SEC, filings)):
            meta, archive = read(args.root, url, cutoff)
            with archive:
                result, tables[name] = audit(archive)
            summary[name] = dict(source=meta, **result)
        print((save_tables(args.output_dir, summary, tables) / "summary.json").resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
