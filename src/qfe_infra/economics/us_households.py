"""CE25B. Conditional household calibrations from named cross-sectional moments.

Callers own survey provenance, information dates, revisions and reference level.
Replacement targets or assumptions describe a separate research project.
"""
from dataclasses import asdict

import numpy as np
from scipy.optimize import brentq

from .distributional import Rules, hank_steady, nonlinear, sequence_jacobian
from .heterogeneous import Savings, _array, _count, _finite, _quantile, rouwenhorst, stationary
from .lifecycle import solve_lifecycle


# Sum male and female survivors per 100,000 births of each sex at ages 25,
# 35, ..., 95. SSA area period life table for 2022, 2025 Trustees Report.
# https://www.ssa.gov/oact/STATS/table4c6_2022_TR2025.html
_SURVIVORS = (196774, 193628, 188781, 180502, 163633, 133582, 79023, 16022)


def _survival():
    counts = np.asarray(_SURVIVORS, dtype=float)
    return np.r_[np.repeat((counts[1:]/counts[:-1])**.1, 10), 0.]


def _ratio_se(moments, uncertainty, numerator, denominator):
    labels = uncertainty["order"]
    covariance = _array(uncertainty["covariance"])
    if len(labels) != len(set(labels)) or covariance.shape != (len(labels), len(labels)):
        raise ValueError("Unaligned survey covariance")
    indices = [labels.index(numerator), labels.index(denominator)]
    pair = covariance[np.ix_(indices, indices)]
    if (not np.allclose(pair, pair.T, rtol=1e-10, atol=1e-12)
            or np.min(np.linalg.eigvalsh(pair)) < -1e-10):
        raise ValueError("Invalid covariance for a ratio")
    gradient = np.array([1., -moments[numerator]/moments[denominator]]) / moments[denominator]
    return float(np.sqrt(max(0., gradient @ pair @ gradient)))


def _sensitivity(moments, uncertainty, numerator, denominator, evaluate):
    se = _ratio_se(moments, uncertainty, numerator, denominator)
    target = moments[numerator]/moments[denominator]
    if not 0 <= se < target:
        raise ValueError("Ratio perturbation would be outside the calibration domain")
    return dict(target=f"{numerator}/{denominator}", se=se, lower=evaluate(target-se),
                upper=evaluate(target+se))


def _capital(labor, wealth_ratio):
    alpha, delta = .33, .05
    # Solve K/w = target using the firm's wage schedule before fitting beta.
    k = ((1-alpha)*wealth_ratio)**(1/(1-alpha))
    wage = (1-alpha)*k**alpha
    rate = alpha*k**(alpha-1)-delta

    def evaluate(beta):
        return stationary(labor, Savings(beta=beta, ceiling=240., points=201),
                          rate=rate, wage=wage)

    beta = brentq(lambda b: evaluate(b).assets-k, .50, min(.999, .999/(1+rate)), xtol=1e-12)
    state = evaluate(beta)
    resources = np.sum(state.consumption*state.mass)+delta*k-k**alpha
    if (abs(state.assets-k) > 1e-7 or abs(resources) > 1e-7
            or state.diagnostics["ceiling_mass"] > 1e-5):
        raise ArithmeticError("Insufficient calibration accuracy or asset range")
    return state, k, float(resources)


def _wealth(labor, moments, uncertainty):
    target = moments["networth"]/moments["income"]
    state, k, goods = _capital(labor, target)
    params = dict(alpha=.33, delta=.05, wage=state.wage, net_rate=state.rate,
                  **asdict(state.preferences))
    comparison = dict(median_networth_over_income=moments["median_networth"]/moments["income"],
                      model_median=state.quantile(.5)/state.wage)
    if "p90_networth" in moments:
        comparison.update(p90_networth_over_income=moments["p90_networth"]/moments["income"],
                          model_p90=state.quantile(.9)/state.wage)
    result = dict(parameters=params, targets=dict(networth_over_income=target),
                  capital=k, diagnostics=dict(state.diagnostics, goods_gap=goods,
                                               asset_gap=state.assets-k), validation=comparison)
    if uncertainty is not None:
        def refit(ratio):
            new = _capital(labor, ratio)[0]
            return dict(beta=new.preferences.beta, net_rate=new.rate)
        result["sensitivity"] = _sensitivity(moments, uncertainty, "networth", "income", refit)
    return result


def _policy(labor, moments, uncertainty, annual, alternative, periods):
    debt = moments["liquid"]/moments["income"]
    pension = moments["retirement"]/moments["income"]
    pulse = .5**np.arange(periods)

    def fit(ratio, rate):
        rules = Rules(rate=(1+rate)**.25-1, debt=4*ratio, pension=4*pension)
        ss = hank_steady(labor, rules, pension_nodes=13)
        jac = sequence_jacobian(ss, periods)
        return ss, jac, jac.response(pulse)

    def scenario(ratio, rate):
        state, _, dy = fit(ratio, rate)
        return dict(beta=state.preferences.beta, annual_real_rate=rate,
                    mpc=state.diagnostics["mpc"], output_derivative=float(dy[0]))

    ss, jac, dy = fit(debt, annual)
    eps = 1e-5
    plus = nonlinear(ss, eps*pulse)
    minus = nonlinear(ss, -eps*pulse)
    error = float(abs((plus.output-minus.output)/(2*eps)-dy).max())
    shock = .0001*pulse
    effect = nonlinear(ss, shock)
    diagnostics = dict(ss.diagnostics, condition=jac.condition, derivative_error=error,
                       local_agreement=error < 1e-5, nonlinear=effect.diagnostics)
    comparison = dict(median_liquid_over_income=moments["median_liquid"]/moments["income"],
                      model_median=_quantile(ss.preferences.grid, ss.mass.sum(axis=1), .5)/4)
    if "p90_liquid" in moments:
        comparison.update(p90_liquid_over_income=moments["p90_liquid"]/moments["income"],
                          model_p90=_quantile(ss.preferences.grid, ss.mass.sum(axis=1), .9)/4)
    if alternative is not None:
        comparison["alternative_rate"] = scenario(debt, alternative)
    params = dict(annual_real_rate=annual, rules=asdict(ss.rules), pension_nodes=13,
                  periods=periods, **asdict(ss.preferences))
    result = dict(parameters=params, diagnostics=diagnostics, validation=comparison,
                  targets=dict(liquid_over_income=debt, retirement_over_income=pension),
                  response=dict(log_innovation=shock.tolist(), output_derivative=dy.tolist(),
                                output_change=(effect.output-1).tolist(),
                                consumption_change=(effect.consumption-(1-ss.rules.spending)).tolist(),
                                inflation=effect.inflation.tolist()))
    if uncertainty is not None:
        result["sensitivity"] = _sensitivity(moments, uncertainty, "liquid", "income",
                                             lambda ratio: scenario(ratio, annual))
    return result


def _ages(labor, moments, uncertainty, annual, alternative):
    ratio = moments["retired_income"]/moments["working_income"]
    survival = _survival()
    preferences = Savings(ceiling=320., points=321)

    def evaluate(target, rate):
        return solve_lifecycle(labor, preferences, earnings=[1.]*40+[target]*31,
                               retirement=40, survival=survival, rate=rate)

    def scenario(target, rate):
        run = evaluate(target, rate)
        return dict(annual_real_rate=rate, saving_at_64=float(run.mean(run.saving)[39]))

    run = evaluate(ratio, annual)
    weights = run.survival_to_age/run.survival_to_age.sum()
    assets = weights @ run.conditional_mass.sum(axis=2)
    income = weights[:40].sum()+ratio*weights[40:].sum()
    comparison = dict(median_networth_over_income=moments["median_networth"]/moments["income"],
                      model_median=float(_quantile(run.grid, assets, .5)/income))
    if alternative is not None:
        comparison["alternative_rate"] = scenario(ratio, alternative)
    params = dict(annual_real_rate=annual, retirement_age=65, first_age=25,
                  survival=survival.tolist(), survival_source="SSA 2022 period table, 2025 TR",
                  excess=[-.12, .2], probability=[.5, .5], shares=[0., .5, 1.],
                  **asdict(preferences))
    diagnostics = dict(cohort_mass_error=float(np.max(abs(run.conditional_mass.sum(axis=(1, 2))-1))),
                       terminal_saving=float(run.saving[-1].max()),
                       ceiling_mass=float(run.conditional_mass[:, -1].sum(axis=1).max()),
                       survival_to_65=float(run.survival_to_age[40]))
    result = dict(parameters=params, diagnostics=diagnostics, validation=comparison,
                  targets=dict(retired_over_working_income=ratio),
                  profile=dict(saving=run.mean(run.saving).tolist(),
                               consumption=run.mean(run.consumption).tolist(),
                               risky=run.mean(run.saving*run.risky_share).tolist()))
    if uncertainty is not None:
        result["sensitivity"] = _sensitivity(moments, uncertainty, "retired_income", "working_income",
                                             lambda target: scenario(target, annual))
    return result


def calibrate_us(moments, *, real_rate=.01, periods=12, uncertainty=None, comparison_rate=None,
                 persistence=.9136):
    """Fit conditional annual Aiyagari, quarterly HANK and annual life-cycle references.

    real_rate and comparison_rate are effective annual net decimal rates for
    the latter two models. Capital returns clear endogenously in Aiyagari.
    Passing survey_statistics()["uncertainty"] adds separate ±1 SE target
    perturbations holding other targets fixed. They are not confidence bounds.
    """
    _count(periods)
    _finite(real_rate, persistence)
    if comparison_rate is not None:
        _finite(comparison_rate)
    if (not 0 < persistence < 1 or real_rate <= -1
            or (comparison_rate is not None and comparison_rate <= -1)):
        raise ValueError("Invalid annual persistence or return")
    positive = ("income", "liquid", "retirement", "networth", "working_income", "retired_income",
                "income_log_sd")
    required = positive + ("median_networth", "median_liquid")
    if any(name not in moments for name in required):
        raise ValueError("Missing calibration or comparison moments")
    _finite(*(moments[key] for key in required), *(moments[k] for k in
             ("p90_networth", "p90_liquid") if k in moments))
    if any(moments[k] <= 0 for k in positive):
        raise ValueError("Expected positive survey calibration targets")
    sd = moments["income_log_sd"]
    yearly = rouwenhorst(5, persistence, sd, transitory_sd=0.)
    quarterly = rouwenhorst(3, persistence**.25, sd, transitory_sd=0.)
    results = dict(aiyagari=_wealth(yearly, moments, uncertainty),
                   hank=_policy(quarterly, moments, uncertainty, real_rate, comparison_rate, periods),
                   lifecycle=_ages(yearly, moments, uncertainty, real_rate, comparison_rate))
    for key, report in results.items():
        report["parameters"].update(annual_persistence=persistence, log_sd=sd,
                                    income_states=3 if key == "hank" else 5)
    return results
