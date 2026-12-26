"""Train, freeze and stress paired synthetic execution and quoting policies on Phase 20B."""
import argparse
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.learning.execution import execution_study
from qfe_infra.learning.making import making_study
from qfe_infra.learning.venue import MID, PERIODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/learning_execution"))
    args = parser.parse_args()
    summary = dict(source="synthetic FIFO", units="ticks, lots, nanoseconds", initial_mid=MID, rounds=PERIODS,
                   python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    tables = {}
    try:
        for name, study in (("execution", execution_study), ("making", making_study)):
            summary[name], data = study()
            tables.update({name+"_"+key: table.rename_axis("row") for key, table in data.items()})
        path = save_tables(args.output_dir, summary, tables)
    except (ValueError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
