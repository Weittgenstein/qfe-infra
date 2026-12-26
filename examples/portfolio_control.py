"""Compare the finite-difference HJB and Merton references with fixed inputs."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import scipy

from qfe_infra.reports import save_tables
from qfe_infra.control import Market, Preferences, merton, solve_hjb


def study():
    market = Market(.02, [.10, .07], [[.04, .01], [.01, .09]])
    horizon, bounds = 2., (np.exp(-1), np.exp(1))
    summary = dict(market=asdict(market), horizon=horizon, bounds=bounds, numpy=np.__version__,
                   scipy=scipy.__version__, preferences={})
    rows = []
    policies = []
    grids = [(41, 256), (81, 256), (161, 32), (161, 64), (161, 128), (161, 256)]
    for name, psi in (("additive", None), ("restriction", .5), ("recursive", .75)):
        pref = Preferences(2., .04, .04, psi)
        summary["preferences"][name] = asdict(pref)
        ref = merton(market, pref, remaining=horizon, wealth=1.)
        for nodes, steps in grids:
            res = solve_hjb(market, pref, horizon=horizon, wealth_bounds=bounds, nodes=nodes, steps=steps)
            rows.append(dict(model=name, nodes=nodes, steps=steps, max_residual=res.residuals.max(),
                             value_relative=max(abs(res.values[-1] * res.wealth / ref.value - 1)),
                             consumption_relative=max(abs(res.consumption[-1] / res.wealth[1:-1]
                                                          / ref.consumption - 1)),
                             weight_absolute=np.max(abs(res.weights[-1] - ref.weights))))
        policies.append(pd.DataFrame(dict(model=name, remaining=res.remaining,
                                          value=res.values[:, nodes//2],
                                          consumption=res.consumption[:, nodes//2-1],
                                          weight_1=res.weights[:, nodes//2-1, 0],
                                          weight_2=res.weights[:, nodes//2-1, 1])))
    return summary, dict(convergence=pd.DataFrame(rows), unit_wealth=pd.concat(policies, ignore_index=True))


if __name__ == "__main__":
    print(save_tables("outputs/portfolio_control", *study()))
