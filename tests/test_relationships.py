from dataclasses import replace

import pytest

from examples.economic_links import study
from qfe_infra.capabilities import discover
from qfe_infra.integration import Observation, Quantity
from qfe_infra.relationships import effective_quarterly_rate, expected_return, firm_cash_flow

AT = "2025-05-01T20:00Z"


def row(name, value=10, **kwargs):
    spec = Quantity("USD", "quarter", "flow", "issuer", "nominal")
    return Observation("X", name, replace(spec, **kwargs), value, AT, AT, AT, "fixture")


def test_catalog_links_resolve_both_ways():
    for ids in discover()["domains"].values():
        for key in ids:
            for edge in discover("inspect", key)["relationships"]:
                assert key in (edge["source"], edge["target"])
                assert edge["condition"] and edge["counterexample"]
                assert edge in discover("inspect", edge["target"])["relationships"]
                assert edge in discover("inspect", edge["source"])["relationships"]


def test_quarterly_compounding_and_separate_exit_distribution():
    base, value, mean = study()
    assert base == 95
    assert value == pytest.approx(sum(95/1.08**(i/4) for i in range(1, 5)))
    assert mean == pytest.approx(1.5/40)
    r = row("effective_yield", -.1, frequency="year", kind="rate", unit="effective decimal")
    assert (1+effective_quarterly_rate(r, as_of=AT).value)**4 == pytest.approx(.9)
    for other in (replace(r, name="rule_innovation"), replace(r, value=-1),
                  replace(r, spec=replace(r.spec, frequency="model period"))):
        with pytest.raises(ValueError):
            effective_quarterly_rate(other, as_of=AT)


def test_fcff_rejects_incomplete_or_stale_mapping():
    cap = row("capex")
    for bad in (replace(cap, entity="Y"), replace(cap, name="earnings"),
                replace(cap, available_at="2025-05-02T20:00Z"), row("capex", unit="EUR"),
                row("capex", kind="stock"), row("capex", basis="real"),
                replace(cap, role="assumed", method="scenario")):
        with pytest.raises(ValueError):
            firm_cash_flow(row("nopat"), bad, row("depreciation"), row("change_in_nwc"), as_of=AT)


def test_horizon_and_measure_are_essential():
    mark = row("spot", unit="USD/share", frequency="session", kind="price", population="equity")
    price = replace(mark, role="estimated", method="mean", name="exit_price",
                    spec=replace(mark.spec, measure="P", frequency="20 sessions"))
    cash = replace(price, spec=replace(price.spec, kind="flow"), name="payout", value=0)
    for bad in (replace(price, name="value"), replace(price, spec=replace(price.spec, measure="Q")),
                replace(price, spec=replace(price.spec, frequency="10 sessions"))):
        with pytest.raises(ValueError):
            expected_return(mark, bad, cash, horizon=20, as_of=AT)
    same = expected_return(mark, price, cash, horizon=20, as_of=AT)
    revised = expected_return(mark, replace(price, method="alternative"), cash, horizon=20, as_of=AT)
    assert same.value == revised.value == 0 and same.digest != revised.digest


def test_both_yield_clocks_survive_in_a_single_research_record():
    from qfe_infra.integration import Information

    annual = row("effective_yield", .05, frequency="year", kind="rate", unit="effective decimal")
    quarter = effective_quarterly_rate(annual, as_of=AT)
    assert len(Information(AT, (annual, quarter)).versions) == 2
    assert "OLS" in discover("inspect", "ar1")["cost"]
