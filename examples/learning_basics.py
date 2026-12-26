"""Offline synthetic RL benchmark. No policy selection on test paths."""
import argparse
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.learning.mdp import mdp_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("mdp", "gradients", "offline", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/learning_basics"))
    args = parser.parse_args()
    summary = dict(source="synthetic", python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    tables = {}
    try:
        if args.study in ("mdp", "all"):
            summary["mdp"], data = mdp_study()
            tables.update(data)
        if args.study in ("gradients", "all"):
            from qfe_infra.learning.gradients import gradient_study
            summary["gradients"], data = gradient_study()
            tables.update(data)
        if args.study in ("offline", "all"):
            import scipy
            from qfe_infra.learning.offline import offline_study
            summary["scipy"] = scipy.__version__
            summary["offline"], data = offline_study()
            tables.update(data)
        path = save_tables(args.output_dir, summary, tables)
    except (ArithmeticError, ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())
    if summary.get("gradients", {}).get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
