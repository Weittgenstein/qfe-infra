import ast
from dataclasses import replace
from random import getstate

import pytest

from qfe_infra.experiments.search import SearchSpace
from qfe_infra.factors import compile_expression


def test_search_is_bounded_stable_and_independent():
    grammar = SearchSpace(windows=(2, 4, 19), max_history=8, max_operators=2)
    state = getstate()
    family = grammar.propose()
    assert state == getstate()
    assert list(family.items()) == list(grammar.propose().items())
    assert list(family)[:4] == list(replace(grammar, budget=4).propose())
    assert family != replace(grammar, seed=100).propose()
    assert len(set(family.values())) == len(family) == grammar.budget
    for name, source in family.items():
        assert compile_expression(name, source).lookback <= grammar.max_history
        assert sum(isinstance(n, (ast.Call, ast.BinOp)) for n in ast.walk(ast.parse(source))) <= 2
    with pytest.raises(ValueError, match="exceeds"):
        replace(grammar, budget=99).propose()


@pytest.mark.parametrize("kwargs", [
    {"windows": ()}, {"windows": (2, 2)}, {"windows": (-1,)}, {"windows": (4096,)},
    {"max_operators": 0}, {"max_history": 0}, {"budget": True}, {"seed": -1},
])
def test_reject_bad_search_plan(kwargs):
    with pytest.raises(ValueError):
        SearchSpace(**kwargs)


def test_generated_family_declared_before_evaluation(tmp_path):
    from qfe_infra.experiments import FactorTrial, Registry
    from qfe_infra.research.demo import demo

    panel = demo(tmp_path, count=4, periods=100)
    db = Registry(tmp_path / "registry")
    search = SearchSpace(budget=3, seed=32)
    proposals = search.propose()
    trials = [FactorTrial(name, 1) for name in proposals]
    options = dict(train_end=panel.sessions[54], validation_end=panel.sessions[80],
                   hypothesis="Seeded price and volume family", search=search)
    with pytest.raises(ValueError, match="declared trials"):
        db.declare(panel, trials[1:], **options)
    key = db.declare(panel, trials, **options)
    spec = db.describe(key)
    assert spec["search"] == search.declaration()
    assert [spec["definitions"][t["factor"]]["expression"] for t in spec["trials"]] == list(proposals.values())
    assert db.history(key) == []
    assert all(r["status"] == "succeeded" for r in db.run(key))
    assert all(r["matched"] for r in db.replay(key))
