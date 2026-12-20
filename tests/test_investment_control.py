from itertools import product

import pytest

from qfe_infra.investment import Account, HedgeTree, HedgePolicy, control_study, audit


def test_common_p_paths_reproduce_optimum_and_observation_prefixes():
    study = control_study()
    rows = {r["method"]: r for r in study["results"]}
    expected = rows["dynamic"]
    assert len(rows) == 7 and expected["ce"] == pytest.approx(12055.8738797, abs=1e-6)
    assert rows["sampled_q"]["ce_loss"] > 0 and rows["myopic"]["ce_loss"] > 0
    for method, paths in study["paths"].items():
        total = 0.
        seen = {}
        assert len(paths) == 64
        for path in paths:
            total += path["probability"]
            for t, lots in enumerate(path["choices"]):
                prefix = path["shocks"][:t]
                assert seen.setdefault(prefix, lots) == lots
        assert total == pytest.approx(1)
        assert rows[method]["ce"] <= expected["ce"]+1e-9
    assert study == control_study()


def test_brute_force_independent_two_date_rebalance():
    # Enumerate the 6^5 portfolios for the five decision nodes. One unit buys
    # the fixed multiplier, which is applied exactly once at entry and payoff.
    tree = HedgeTree(flows=(0, 0), gamma=1., cash=18_000)
    actions = list(product((0, 4, 8), (0, 1)))
    lookup = {}
    for initial, child in product(actions, repeat=2):
        q, p = initial
        a, b = child
        for step in range(4):
            stock, _, mark = tree.markets((step,))
            if mark == 0 and p != b:
                continue
            cash = 18_000 - q*1000 - 8*p*60 - 4*(q+p)
            cash += (q-a)*stock+8*(p-b)*mark - 4*(abs(q-a)+abs(p-b))
            continuation = 0.
            for i, chance in enumerate(tree.probabilities((step,))):
                share, index, _ = tree.markets((step, i))
                ending = cash+a*share+8*b*max(0, 1000-index)
                continuation += chance*tree.utility(ending)
            lookup[initial, step, child] = continuation*tree.probabilities(())[step]
    values = [sum(lookup.get((initial, j, child), float("-inf")) for j, child in enumerate(children))
              for initial in actions for children in product(actions, repeat=4)]
    assert max(values) == pytest.approx(HedgePolicy(tree, "dynamic").optimal_value(), abs=1e-12)


def test_tree_put_and_share_are_q_martingales():
    tree = HedgeTree()
    for step in range(3):
        for prefix in product(range(4), repeat=step):
            prices = tree.markets(prefix)
            next_prices = [tree.markets(prefix+(i,)) for i in range(4)]
            for j, price in enumerate(prices):
                assert 4*price == sum(row[j] for row in next_prices)


def test_household_flows_and_constraints():
    book = Account(1000)
    book.cashflow("2025-01-01T20:00Z", income=150, liability=300)
    with pytest.raises(ValueError, match="cash"):
        book.cashflow("2025-02-01T20:00Z", liability=851)
    assert audit(book)["cash"] == 850
    with pytest.raises(ValueError):
        HedgeTree(flows=(-12_000,))
    with pytest.raises(ValueError):
        HedgeTree(up=(.7, 1., .7))
    with pytest.raises(ValueError):
        HedgeTree(index_step=330, basis_step=10)
    with pytest.raises(ValueError):
        HedgePolicy(HedgeTree(), "oracle")


def test_venues_change_wealth_relative_to_the_mark_based_hedge():
    from examples.investment_system import compare
    result = compare()
    assert result["first_scenario_nav"] == 118769
    assert result["ledger"] == dict(cash=68769, positions={"A": 100}, fees=101, fills=6)
    at_marks = result["protection"][2]["wealth"][0]
    assert at_marks-result["first_scenario_nav"] == result["execution"]["shortfall"]-101 == 130
