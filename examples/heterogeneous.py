"""CE22. Compare resolution, asset limits and the retirement savings problem."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.economics.heterogeneous import Savings, aiyagari, huggett, rouwenhorst
from qfe_infra.economics.lifecycle import solve_lifecycle


def study():
    income = rouwenhorst()
    rows = []
    for points, limit in ((81, 80.), (161, 80.), (321, 80.), (321, 120.)):
        start = perf_counter()
        state = aiyagari(income, Savings(points=points, ceiling=limit))
        rows.append(dict(points=points, ceiling=limit, seconds=perf_counter()-start, rate=state.rate,
                         capital=state.assets, wealth_p50=state.quantile(.5),
                         wealth_p90=state.quantile(.9), **state.diagnostics))
    bond = huggett(income, Savings(floor=-2))
    life = solve_lifecycle(income, Savings(points=101, ceiling=40), earnings=[1.]*40+[.5]*25,
                           retirement=40, survival=[.997]*40+[.97]*24+[0.])
    ages = pd.DataFrame(dict(age=np.arange(25, 90), alive=life.survival_to_age,
                             consumption=life.mean(life.consumption), saving=life.mean(life.saving),
                             risky=life.mean(life.saving*life.risky_share), estate=life.expected_estate))
    return (dict(units="annual goods and decimal net rates", inputs="synthetic",
                 bond_rate=bond.rate, bond_gap=bond.assets, bond_diagnostics=bond.diagnostics),
            dict(refinement=pd.DataFrame(rows), cohort=ages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/heterogeneous"))
    args = parser.parse_args()
    print(save_tables(args.output_dir, *study()))
