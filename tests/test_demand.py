from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.economics.demand import estimate_demand
from examples.julia_demand import panel


def study(rows):
    return estimate_demand(rows, as_of="2023-01-01T00:00Z",
                           identification="Independent simulated supply moves price only")


def test_demand_matches_within_iv_and_ignores_revisions_until_visible():
    rows = panel()
    late = replace(rows[0], revision="amended", published_at="2021-12-01T12:00Z",
                   available_at="2023-01-01T00:01Z", quantity=1e4)
    result = study([late, *rows[::-1]])
    assert result.sample.revision.eq("first").all()
    assert result.iv.first_stage.at["log_price", "partial_r_squared"] > .4
    assert result.descriptive.params.log_price > -.8
    assert result.iv.regression.params.log_price == pytest.approx(-1.2, abs=.15)
    assert result.iv.regression.diagnostics["cluster_counts"] == [28, 36]

    def within(v):
        return (v - v.groupby(level=["asset", "investor"]).transform("mean")
                - v.groupby(level="period").transform("mean") + v.mean())

    z = within(result.sample.supply_shift)
    beta = (z @ within(np.log(result.sample.quantity))) / (z @ within(np.log(result.sample.price)))
    assert result.iv.regression.params.log_price == pytest.approx(beta)
    later = estimate_demand(rows + [late], as_of=late.available_at, identification=result.identification)
    assert later.sample.iloc[0].revision == "amended"
    assert later.iv.regression.params.log_price != pytest.approx(beta)


def test_demand_guards():
    rows = panel()
    for update in (dict(quantity=0), dict(price=-1), dict(supply_shift=np.nan),
                   dict(source=""), dict(available_at="2020-01-01")):
        with pytest.raises(ValueError):
            replace(rows[0], **update)
    with pytest.raises(ValueError, match="Inconsistent"):
        study([replace(rows[0], price=1), *rows[1:]])
    with pytest.raises(ValueError, match="Ambiguous"):
        study([*rows, rows[0]])
    with pytest.raises(ValueError, match="Rank-deficient"):
        study([replace(row, supply_shift=0.) for row in rows])
    with pytest.raises(ValueError, match="exclusion"):
        estimate_demand(rows, as_of=rows[-1].available_at, identification="")
