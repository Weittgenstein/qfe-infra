"""Validate entry points, negative scope and numerical content of the installed guide."""
from importlib import import_module
import json
from math import exp
from pathlib import Path
import subprocess
import sys

import pytest

from qfe_infra import capabilities
from qfe_infra.capabilities import constraints, discover

IDS = [name for group in discover()["domains"].values() for name in group]


def hits(query):
    return [entry["id"] for entry in discover("search", query)["matches"]]


def test_multiple_mechanisms_and_real_scope_restriction(monkeypatch):
    assert "hank" in hits("stock revaluation")
    assert "settlement" in hits("receivables")
    assert {"hank", "distributional_hank", "rate_target"} <= set(hits("interest rate shock"))
    assert hits("HANK") == ["distributional_hank", "hank"]
    assert set(hits("美联储加息对家庭消费有什么影响？")) == {"distributional_hank", "hank"}
    assert set(hits("conditional volatility")) == {"ewma", "garch"}
    assert hits("two-way clustered IV with fixed effects")[0] == "panel_iv"
    assert {"forward", "european_option"} <= set(hits("carry"))
    assert "USD only" in discover("inspect", "futures")["limitations"]
    assert discover("search", "interstellar")["status"] == "not_indexed"
    assert discover("inspect", "no_such_method")["status"] == "not_indexed"
    assert "quarter" == discover("inspect", "distributional_hank")["period"]
    monkeypatch.setattr(capabilities, "which", lambda name: None)
    assert constraints("hank", period="quarter", inputs_ready=False, authorized=False) == [
        "period_mismatch", "missing_runtime", "missing_inputs", "missing_grant"]
    assert constraints("unlisted", period="hour", inputs_ready=True, authorized=True) == ["not_indexed"]
    assert not constraints("valuation", period="cash flow period", inputs_ready=True, authorized=True)
    with pytest.raises(ValueError):
        constraints("valuation", period="cash flow period", inputs_ready=True, authorized="true")


@pytest.mark.parametrize("args", [("search",), ("inspect", ""), ("overview", "private"),
                                  ("run", "iv"), ("evidence", None), ("search", "X"*201)])
def test_invalid_queries(args):
    with pytest.raises(ValueError):
        discover(*args)


def test_base_discovery_needs_no_specialist_or_model_client(tmp_path):
    code = """
import sys
for package in ('arch','linearmodels','statsmodels','scipy','pyarrow','pydantic','mcp','llama_cpp'):
    sys.modules[package] = None
from qfe_infra.capabilities import discover
assert discover('search','EWMA')['matches'][0]['id'] == 'ewma'
assert 'arch' in discover('inspect','ewma')['missing_runtime']
assert 'qfe_infra.economics.distributional' not in sys.modules
assert 'qfe_infra.qah' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())


def test_progressive_read_budget_and_identity():
    assert len(IDS) == len(set(IDS))
    assert len(json.dumps(discover()).encode()) <= 1024
    for key in IDS:
        packets = [discover(view, key) for view in ("search", "inspect", "evidence")]
        assert key in [m["id"] for m in packets[0]["matches"]]
        assert len(packets[0]["matches"]) <= 5 and "example" not in packets[1]
        assert packets[1]["entry"] == packets[2]["entry"]
        assert (Path(__file__).resolve().parents[1]/packets[2]["source"]).is_file()
        assert sum(len(json.dumps(p, sort_keys=True).encode()) for p in packets) <= 4096
        packets[1]["requires"].append("untrusted")
        assert "untrusted" not in discover("inspect", key)["requires"]


@pytest.mark.parametrize("key", IDS)
def test_installed_public_examples(key):
    card = discover("inspect", key)
    if card["missing_runtime"]:
        pytest.skip(f"Requires {card['missing_runtime']}")
    if key == "hank" and not Path("outputs/ce-depot/packages/JSON").is_dir():
        pytest.skip("CE1 Julia depot required")
    module, _, name = card["entry"].rpartition(".")
    entry = getattr(import_module(module), name)
    assert callable(entry) and not name.startswith("_")
    # The example comes only from the source-controlled package. No user input.
    ns = {}
    exec(compile(discover("evidence", key)["example"], key, "exec"), ns)
    assert ns[name] is entry
    result = ns["result"]
    if key == "panel_iv":
        assert result == [30, 20]
    elif key == "ewma":
        expected = .94**2 * .01**2 + .06 * (.94 * .02**2 + .03**2)
        assert result == pytest.approx(5 * expected)
    elif key == "european_option":
        from dataclasses import replace
        m, p, price, factor = (ns[k] for k in ("m", "p", "black_scholes", "factor"))
        bump = .001
        def put(spot):
            return price(replace(m, spot=spot*factor), p)
        assert result[1] == pytest.approx((put(100+bump) - put(100-bump)) / (2*bump), abs=1e-8)
    elif key == "forward":
        assert result == pytest.approx(100 * exp(-.02))
    elif key == "hank":
        assert [x["assets"] for x in result] == [1, 2]
    elif key == "distributional_hank":
        assert 0 < result[0] - 1.005 < .0001
    elif key == "gmm":
        assert result["mean"] == pytest.approx(2.)
    elif key == "portfolio":
        assert result["A"] == pytest.approx(.09 / (.04 + .09), abs=1e-6)
    elif key == "valuation":
        assert result == pytest.approx(75/1.08 + 980/1.08**2)
    else:
        assert result is not None
