"""Run matched premia, derivative revaluation and frozen scenario policies offline."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.joint.study import premia_study, scenario_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("premia", "scenarios", "policies", "all"), default="all")
    parser.add_argument("--fred", type=Path, help="Archived A191RL1Q225SBEA for initial calibration only")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/joint"))
    args = parser.parse_args()
    if args.fred and args.study not in ("policies", "all"):
        parser.error("--fred requires policies or all")
    summary, tables = {}, {}
    try:
        for name in ("premia", "scenarios", "policies"):
            if args.study not in (name, "all"):
                continue
            if name == "policies":
                from qfe_infra.joint.policy import policy_study
                meta, frames = policy_study(fred=args.fred)
            else:
                meta, frames = premia_study() if name == "premia" else scenario_study()
            summary[name] = meta
            tables.update({name+"_"+key: value for key, value in frames.items()})
        output = save_tables(args.output_dir, summary, tables)
    except (ValueError, KeyError, RuntimeError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))
    print((output/"summary.json").resolve())


if __name__ == "__main__":
    main()
