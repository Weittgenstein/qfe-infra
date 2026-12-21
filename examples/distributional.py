"""CE24. Compare local sensitivities and nonlinear equilibrium paths."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.economics.distributional import Rules, hank_steady, nonlinear, sequence_jacobian
from qfe_infra.economics.heterogeneous import Savings, rouwenhorst


def study():
    labor = rouwenhorst(3, .94, .35, transitory_sd=0.)
    sensitivity, paths = [], []
    for nodes, points, slope, horizon in [(5, 81, .05, 12), (9, 81, .05, 12),
                                           (5, 161, .05, 12), (5, 81, .10, 12),
                                           (5, 81, .05, 24)]:
        start = perf_counter()
        ss = hank_steady(labor, Rules(slope=slope), preferences=Savings(points=points, ceiling=48.),
                         pension_nodes=nodes)
        jac = sequence_jacobian(ss, horizon)
        build_seconds = perf_counter()-start
        response = .5**np.arange(horizon)
        linear = jac.response(response)
        eps = 1e-5
        start = perf_counter()
        plus = nonlinear(ss, eps*response)
        minus = nonlinear(ss, -eps*response)
        error = abs((plus.output-minus.output)/(2*eps)-linear).max()
        sensitivity.append(dict(pensions=nodes, liquid=points, slope=slope, horizon=horizon,
                                beta=ss.preferences.beta, mpc=ss.diagnostics["mpc"],
                                output_derivative=linear[0], error=error, condition=jac.condition,
                                build_seconds=build_seconds, two_paths_seconds=perf_counter()-start,
                                terminal_distance=plus.diagnostics["terminal_l1"]))
        if len(sensitivity) == 1:
            for size in (.0001, .01):
                scenario = nonlinear(ss, size*response)
                paths.append(pd.DataFrame(dict(period=np.arange(horizon), size=size, linear=size*linear,
                                               nonlinear=scenario.output-1,
                                               consumption=scenario.consumption,
                                               tax=scenario.tax, inflation=scenario.inflation,
                                               max_switched_mass=scenario.diagnostics["switched_mass"])))
    return (dict(basis="quarterly, synthetic", price_changes="log", output="steady GDP units"),
            dict(sensitivity=pd.DataFrame(sensitivity), paths=pd.concat(paths, ignore_index=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/distributional"))
    args = parser.parse_args()
    print(save_tables(args.output_dir, *study()))
