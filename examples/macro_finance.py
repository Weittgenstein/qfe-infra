"""Compare matched monetary paths, optionally applying their impact prices to a pinned SCF file."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.datasets.models import instant
from qfe_infra.economics.macro_finance import macro_finance_study


def survey(report, tables, root, as_of):
    from qfe_infra.economics import survey_exposure
    if __package__:
        from . import public_surveys
    else:
        import public_surveys

    cutoff = instant(as_of if as_of is not None else datetime.now(timezone.utc))
    meta, archive = public_surveys.read(root, public_surveys.SCF, cutoff)
    summaries, wealth, implicates = {}, {}, {}
    with archive:
        for design, point in report["diagnostics"]["tightening"].items():
            summaries[design], data = survey_exposure.survey_exposure(
                archive, rate_change=point["rate_change"], equity_return=point["equity_return"])
            wealth[design], implicates[design] = data["wealth"], data["implicates"]
    report["survey"] = dict(source=meta, as_of=cutoff.isoformat(), scenario="tightening", period=1,
                            scope="Static SCF repricing only. No feedback or consumption estimate.",
                            designs=summaries)
    for module in (public_surveys, survey_exposure):
        source = Path(module.__file__)
        report["source_sha256"][source.name] = sha256(source.read_bytes()).hexdigest()
    tables["scf_wealth"] = pd.concat(wealth, names=["design"])
    tables["scf_implicates"] = pd.concat(implicates, names=["design"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/macro_finance"))
    parser.add_argument("--scf-root", type=Path, help="Use an existing SCF archive, never download")
    parser.add_argument("--as-of", help="Local SCF availability cutoff with timezone (default now)")
    args = parser.parse_args(argv)
    if args.as_of and args.scf_root is None:
        parser.error("--as-of requires --scf-root")
    try:
        report, tables = macro_finance_study()
        report["pandas"] = pd.__version__
        report["source_sha256"]["examples/macro_finance.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
        if args.scf_root is not None:
            survey(report, tables, args.scf_root, args.as_of)
        print((save_tables(args.output_dir, report, tables) / "summary.json").resolve())
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
