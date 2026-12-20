"""18C. A price-taking investor evaluates frozen scenario rules on paired model dates."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from ..asset_pricing.kernels import compare_kernels
from ..control.costs import solve_costs
from ..econometrics import block_mean_interval
from ..economics.equilibrium import tree_study, tree_table
from ..economics.estimation import RBC, fit_prefixes, provenance
from ..economics.measurement import rbc_systems
from ..economics.pricing_study import claim_returns, sample_tree
from ..economics.structural import require
from ..economics.structural_study import FIRST, _releases
from ..economics.study import archived_gdp

FREEZE = pd.Timestamp("2021-12-31T23:59:59Z")
CAPITAL = 100.
GAMMA = 3.
COST = .0001
LIABILITY = 101.5


def _calibrate(fred, runtime):
    report, systems = rbc_systems(RBC.rhos, **runtime)
    quarters = pd.period_range(FIRST, "2021Q3", freq="Q")
    if fred is None:
        model = systems[np.flatnonzero(np.isclose(RBC.rhos, .7)).item()]
        data = pd.DataFrame(dict(log_growth=model.simulate(len(quarters), .006, 1804)), index=quarters)
        source = dict(kind="synthetic", seed=1804, rho=.7, sd=.006)
    else:
        rows, source = archived_gdp([fred], FREEZE, growth_only=True)
        data = _releases(rows, FREEZE)
        require(data.index.equals(quarters), "Expected all 29 first releases through 2021Q3")
    posterior = next(fit_prefixes(RBC, systems, data.log_growth.to_numpy(), [len(data)]))["flat"]
    estimates = posterior.summary
    tree_report, models = tree_study(shock_parameters=(estimates["rho"], estimates["sd"]), **runtime)
    calibration = dict(source=source, as_of=FREEZE.isoformat(), rbc=report, grid=asdict(RBC),
                       posterior=estimates, equilibrium=tree_report, **provenance())
    return calibration, models["estimated"], data


def frozen_policies(tree, training):
    """Ex ante state is observable. The empirical rule resamples unconditional training excess returns."""
    require(len(training) >= 2 and training.index.is_unique and training.index.is_monotonic_increasing,
            "Expected chronological policy training data")
    scenarios = claim_returns(tree)["news"]
    excess = training.news.to_numpy()
    rows = []
    for i, safe in enumerate(tree.safe):
        laws = dict(structural=(scenarios[i], tree.probability[i]),
                    empirical=(safe+excess, np.full(len(excess), 1/len(excess))))
        for rule, (gross, prob) in laws.items():
            # The risky claim pays out in cash. Charge the purchase cost once.
            band = solve_costs(gross, prob, safe_gross=safe, gamma=GAMMA, periods=1,
                               cost=COST, nodes=51).bands[0]
            trade = band.execute(CAPITAL, 0.)
            rows.append(dict(rule=rule, state=i, train_end=training.index[-1], safe=safe,
                             forecast=prob @ gross, weight=trade.weight,
                             purchase=trade.trade, fee=trade.fee, cash=trade.cash))
    return pd.DataFrame(rows).set_index(["rule", "state"])


def evaluate_policies(policies, test):
    """Separate one-quarter accounts. The same payoff realizes for both decisions."""
    require(len(test) > 4 and test.index.is_unique and test.index.is_monotonic_increasing
            and policies.train_end.nunique() == 1 and (policies.train_end < test.index[0]).all(),
            "Expected chronological held-out observations after policy freeze")
    ledgers, welfare = {}, {}
    for rule, schedule in policies.groupby(level="rule"):
        lookup = schedule.droplevel("rule").loc[test.state].set_axis(test.index)
        require(np.allclose(lookup.safe, test.safe, rtol=0, atol=1e-12), "Mismatched short rate")
        gross = test.safe+test.news
        terminal = lookup.cash*test.safe+lookup.purchase*gross
        from_weights = (CAPITAL-lookup.fee)*(test.safe+lookup.weight*test.news)
        require((gross > 0).all() and (terminal > 0).all() and np.max(abs(from_weights-terminal)) < 1e-10
                and np.max(abs(lookup.purchase*COST-lookup.fee)) < 1e-10
                and np.max(abs(lookup.purchase+lookup.fee+lookup.cash-CAPITAL)) < 1e-10,
                "Policy settlement failed")
        shortfall = (LIABILITY-terminal).clip(lower=0.)
        error = lookup.forecast-gross
        ledgers[rule] = lookup.assign(state=test.state, realized=gross, error=error, terminal=terminal,
                                      shortfall=shortfall)
        welfare[rule] = dict(rmse=np.sqrt(error.pow(2).mean()), mae=error.abs().mean(),
                             consumption_equivalent=terminal.pow(1-GAMMA).mean()**(1/(1-GAMMA)),
                             mean_shortfall=shortfall.mean(), shortfall_probability=(shortfall > 0).mean(),
                             mean_cost=lookup.fee.mean())
    gap = ledgers["structural"].error.abs()-ledgers["empirical"].error.abs()
    return welfare, pd.concat(ledgers, names=["rule", "date"]), block_mean_interval(gap, block=4, seed=1806)


def policy_study(*, fred=None, **runtime):
    calibration, tree, data = _calibrate(fred, runtime)
    dates = pd.period_range("2022Q1", periods=400, freq="Q").asfreq("D").to_timestamp().tz_localize("UTC")
    sample = sample_tree(tree, dates.rename("date"), 1805)
    split = 240
    policies = frozen_policies(tree, sample.iloc[:split])
    performance, ledgers, gap = evaluate_policies(policies, sample.iloc[split:])
    pricing, tables = compare_kernels(sample[["news", "growth", "interaction"]], sample[["market"]],
                                      sample.sdf, train_end=dates[split-1], holdout=["interaction"], lags=3)
    summary = dict(kind="synthetic market", calibration=calibration, seed=1805, pricing=pricing,
                   forecast="gross one-quarter real return on claim paying 1 + 0.1 * next state sign",
                   scenarios=dict(structural="conditional P", empirical="training excess returns plus current safe"),
                   investor=dict(capital=CAPITAL, gamma=GAMMA, purchase_cost=COST, liability=LIABILITY),
                   performance=performance, mae_gap=gap, clock="synthetic quarterly, terminal consumption")
    return summary, dict(calibration=data, branches=tree_table({"estimated": tree}), sample=sample,
                         policies=policies, accounts=ledgers, **tables)
