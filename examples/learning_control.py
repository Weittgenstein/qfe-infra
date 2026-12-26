"""Offline Phase 21B control, hedge and welfare studies with fixed training budgets."""
import argparse
from importlib.metadata import version
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.learning.continuous import continuous_study
from qfe_infra.learning.hedge import hedge_study
from qfe_infra.learning.welfare import welfare_study


def main():
    studies = dict(continuous=continuous_study, hedge=hedge_study, welfare=welfare_study)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(*studies, "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/learning-control"))
    args = parser.parse_args()
    summary = dict(inputs="synthetic", versions={p: version(p) for p in ("numpy", "pandas", "scipy")})
    tables, failed = {}, False
    try:
        for name, study in studies.items():
            if args.study not in ("all", name):
                continue
            summary[name], results = study()
            failed |= bool(summary[name]["failures"])
            tables.update({name+"_"+k: v for k, v in results.items()})
        path = save_tables(args.output_dir, summary, tables)
    except (ValueError, ArithmeticError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
