"""Revalue the pinned SCF cross-section under common, hypothetical one-period shocks."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.datasets.models import instant
from qfe_infra.economics.survey_exposure import survey_exposure

if __package__:
    from .public_surveys import SCF, read
else:
    from public_surveys import SCF, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scf-root", type=Path, default=Path("market_data/expansion/survey"))
    parser.add_argument("--as-of", help="Local archive cutoff with timezone (default now)")
    parser.add_argument("--rate-change", type=float, default=.0025, help="Absolute one-period rate change")
    parser.add_argument("--equity-return", type=float, default=-.10, help="Simple equity price return")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/survey_exposure"))
    args = parser.parse_args(argv)
    try:
        cutoff = instant(datetime.now(timezone.utc) if args.as_of is None else args.as_of)
        meta, archive = read(args.scf_root, SCF, cutoff)
        with archive:
            report, tables = survey_exposure(archive, rate_change=args.rate_change,
                                             equity_return=args.equity_return)
        report.update(as_of=cutoff.isoformat(), source=meta, numpy=np.__version__, pandas=pd.__version__)
        print((save_tables(args.output_dir, report, tables) / "summary.json").resolve())
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
