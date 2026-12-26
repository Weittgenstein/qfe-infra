"""A synthetic quarterly yield target with distributional checks. No external data."""
import json

import numpy as np

from qfe_infra.economics.distributional import hank_steady, nonlinear, sequence_jacobian
from qfe_infra.economics.heterogeneous import Savings, rouwenhorst
from qfe_infra.economics.policy_experiment import group_consumption, rate_change_bp, target_rate


def study(points=81, pension_nodes=5, periods=12):
    income = rouwenhorst(3, .94, .35, transitory_sd=0.)
    state = hank_steady(income, preferences=Savings(points=points, ceiling=48),
                        pension_nodes=pension_nodes)
    shape = .5**np.arange(periods)

    def impact(amplitude):
        path = nonlinear(state, amplitude*shape)
        return float(rate_change_bp(state, path, convention="quarterly")[0])

    # Hold the shape constant. One proportional rescaling ignores curvature.
    raw = impact(.0025)
    scaled = impact(.0025 * 25/raw)
    run = target_rate(state, shape, target_bp=25., period=0, convention="quarterly",
                      bracket=(0., .01))
    np.testing.assert_allclose(run.path.nominal[0], 1 + state.rules.rate + .0025,
                               rtol=0., atol=run.tolerance_bp/10_000)
    linear = sequence_jacobian(state, periods)
    errors = {}
    for size in (1e-5, run.amplitude):
        news = size*shape
        actual = nonlinear(state, news).output - 1
        errors[str(size)] = float(np.max(abs(linear.response(news) - actual)))
    changes = {}
    for membership in ("initial", "current"):
        groups = group_consumption(state, run.path, grouping=membership)
        np.testing.assert_allclose(groups.change @ groups.weights,
                                   run.path.consumption - (1-state.rules.spending),
                                   atol=1e-8, rtol=0.)
        changes[membership] = groups.change[:2].tolist()
    return dict(liquid_points=points, pension_nodes=pension_nodes, quarters=periods,
                raw_bp=raw, scaled_bp=scaled, target_bp=run.target_bp,
                quarterly_log_innovation=run.amplitude, achieved_bp=run.achieved_bp,
                impact_output_change=run.path.output[0]-1, terminal_l1=run.path.diagnostics["terminal_l1"],
                max_linear_output_errors=errors, wealth_quintile_changes=changes)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
