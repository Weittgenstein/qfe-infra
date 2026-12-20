import shutil

import numpy as np
import pytest

from qfe_infra.economics import equilibrium as eq
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def trees():
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return eq.tree_study()


def test_lucas_and_recursive_limits(trees):
    report, models = trees
    p = report["parameters"]
    g = np.exp(p["mu"]+p["sigma"]*np.array([-1, 1]))
    k = p["beta"]*np.mean(g**-4)
    np.testing.assert_allclose(models["lucas"].ratio, k/(1-k), atol=1e-9, rtol=0)
    for key in ("lucas", "additive"):
        m = models[key]
        np.testing.assert_allclose(m.sdf, p["beta"]*m.growth**-5, atol=1e-11)
    for key in ("lucas", "additive", "iid"):
        assert np.max(abs(models[key].premia()["news"])) < 1e-12
    m = models["recursive"]
    assert m.premia()["news"].min() > 0
    assert np.all(models["risk_aversion"].premia()["total"] > m.premia()["total"])
    assert np.all(models["elasticity"].ratio > m.ratio)
    assert len(eq.tree_table(models)) == 48


def test_individual_perturbations_at_clearing(trees):
    report, models = trees
    beta = report["parameters"]["beta"]
    for c in report["parameters"]["cases"]:
        tree = models[c["name"]]
        a, b = 1-1/c["psi"], 1-c["gamma"]
        z = tree.ratio
        v = ((1-beta)*(1+z))**(1/a)
        for i in range(2):
            def utility(stock, cash):
                today = 1-stock-cash
                resources = tree.growth[i]*(1+z.repeat(2)) + stock*tree.gross[i]+cash*tree.safe[i]
                future = (v/(1+z)).repeat(2)*resources
                lottery = tree.probability[i] @ (future**b)
                return ((1-beta)*today**a + beta*lottery**(a/b))**(1/a)
            assert utility(0, 0) == pytest.approx(v[i])
            for trade in (.01, -.01):
                assert utility(trade, 0) < utility(0, 0)
                assert utility(0, trade) < utility(0, 0)
                assert utility(trade, -trade) < utility(0, 0)


@pytest.mark.parametrize("field", ["ratio", "iterations", "name", "missing", 0, 3, 4, 5, 6])
def test_reject_damaged_tree(trees, field):
    report, models = trees
    params = report["parameters"]
    rows = []
    for name, table in eq.tree_table(models).groupby(level=0, sort=False):
        data = table.reset_index()
        keys = data[["state", "next_state", "transitory"]].to_numpy()+1
        values = data[["probability", "growth", "gross", "sdf"]].to_numpy()
        rows.append(dict(name=name, ratio=models[name].ratio.tolist(), iterations=1000,
                         rows=np.column_stack([keys, values]).tolist()))
    eq.verify(params, rows)
    if field == "missing":
        rows.pop()
    elif field == "ratio":
        rows[0]["ratio"][0] += .1
    elif isinstance(field, str):
        rows[0][field] = 0
    else:
        rows[0]["rows"][0][field] += .01
    with pytest.raises(ValueError):
        eq.verify(params, rows)
