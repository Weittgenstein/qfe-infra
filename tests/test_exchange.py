from copy import deepcopy
import shutil

import numpy as np
import pytest
from scipy.optimize import minimize

from qfe_infra.economics import exchange
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def study():
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return exchange.exchange_study()


def test_optimize_each_household_independently(study):
    report, cases = study
    p = report["parameters"]
    assert len(exchange.exchange_table(cases)) == 4
    for case in cases:
        prices = np.array([case["stock_price"], case["bond_price"]])
        for i, agent in enumerate(case["agents"]):
            def consumption(x):
                now = p["income"][i] + prices @ ([.5, 0]-x)
                future = p["future"][i]+np.array(p["dividend"])*x[0]+x[1]
                return np.r_[now, future]

            def objective(x):
                q = 1-p["gamma"][i]
                utility = np.maximum(consumption(x), .01)**q/q
                return -utility[0]-p["beta"][i]*(p["probability"] @ utility[1:])

            result = minimize(objective, [.5, 0], method="SLSQP", bounds=[(0., None), (case["floor"], None)],
                              constraints={"type": "ineq", "fun": lambda x: consumption(x)-.05},
                              options={"ftol": 1e-13})
            assert result.success
            np.testing.assert_allclose(result.x, [agent["stock"], agent["bond"]], atol=2e-6)
    assert cases[1]["agents"][0]["wedge"] > .13
    assert cases[1]["bond_price"] > cases[0]["bond_price"]


@pytest.mark.parametrize("key", ["stock", "bond", "wedge", "future", "now", "tree_error",
                                 "stock_price", "bond_price", "binding"])
def test_reject_mismatched_exchange(study, key):
    data = deepcopy(study[1])
    row = data[-1]
    if key == "binding":
        row[key] = False
    elif key in row:
        row[key] += .01
    elif key == "future":
        row["agents"][0]["future"][1] += .01
    else:
        row["agents"][0][key] += .01
    with pytest.raises(ValueError):
        exchange.verify(study[0]["parameters"], data)
