"""Standalone project. Compare a new release feed and fit before funding one liability."""
import argparse
from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra.control.income import solve_income
from qfe_infra.control.market import Control, Interval, Market, simulate
from qfe_infra.datasets.macro import Observation, fred
from qfe_infra.datasets.models import instant
from qfe_infra.economics import editions, reference, reference_gdp
from qfe_infra.economics.us_macro import evaluate_rbc


UNIT = "percent q/q SAAR"
GDP = "A191RL1Q225SBEA"
END = "2025-03-31T23:59:59Z"


def export(rows, path):
    """Emulate another provider that delivers every release one day later."""
    with path.open("x", encoding="utf-8") as fp:
        for row in rows:
            delayed = row.available+pd.Timedelta(days=1)
            until = None if row.valid_until is None else row.valid_until+pd.Timedelta(days=1)
            data = dict(asdict(row), available=delayed, valid_until=until, source="desk:"+row.source)
            print(json.dumps(data, default=str, allow_nan=False), file=fp)


def read_feed(path, *, as_of):
    data = path.read_bytes()
    rows = []
    for line in data.splitlines():
        fields = json.loads(line)
        fields["period"] = date.fromisoformat(fields["period"])
        row = Observation(**fields)
        if row.series != GDP or row.unit != UNIT or row.ingested > instant(as_of):
            raise ValueError("Wrong series, unit or receipt")
        rows.append(row)
    return rows, sha256(data).hexdigest()


def fund(growth):
    """Synthetic one-quarter scenario. Only expected labor income responds to growth."""
    if not np.isfinite(growth) or growth <= -100:
        raise ValueError("Invalid annualized growth")
    income = 20*(1+growth/100)**.25
    tree = solve_income([.90, 1.14], safe_gross=1., wealth=100., income=[income],
                        income_risk=.25, correlation=0., liability=90., gamma=2., floor=5.)
    weight = float(tree.weights[0][0])
    market = Market(0., (.08,), ((.24**2,),))
    # Mark the risky asset on two exogenous paths, then add labor receipts off account.
    net = []
    for price in (90., 114.):
        bar = Interval(1/252, (100.,), 1/252+.25, (price,))
        ledger, = simulate(market, 100., [100.], [bar], lambda state: Control((weight,)))
        np.testing.assert_allclose([ledger.after.cash, *ledger.after.shares], [100*(1-weight), weight],
                                   rtol=0, atol=1e-10)
        net.extend(ledger.close.wealth+income*w-90 for w in (.75, 1.25))
    np.testing.assert_allclose(net, tree.surplus, rtol=0, atol=1e-10)
    # Independent concave one-dimensional first-order check.
    derivative = float(np.mean(np.array([-10., -10., 14., 14.])/np.maximum(net, 5)**2))
    if abs(np.clip(weight+derivative, 0., 1.)-weight) > 1e-8:
        raise ArithmeticError("Marginal utility check failed")
    return dict(income=income, weight=weight, surplus=net, derivative=derivative)


def transfer(records, pins, root, out, *, as_of, depot, feed=None):
    def get(name):
        return editions.load(records/(name+".json"), as_of=as_of, name=name,
                             digest=pins[name], country="US")
    base = get("us_rbc")
    original = editions.restore_rbc(base, as_of=as_of, digest=pins[base.name])
    out.mkdir(parents=True, exist_ok=False)
    solved = reference.solve("rbc", depot=depot)
    baseline = out/"benchmark.json"
    l1 = reference.load(baseline, digest=solved.save(baseline), name="rbc", as_of=as_of)
    if l1.card["level"] != 1 or l1.parameters != original.parameters:
        raise ValueError("Unexpected benchmark")
    if feed is None:
        matched = [p.parent for p in (root/"economic").glob("fred-*/manifest.json")
                   if json.loads(p.read_bytes())["sha256"] == base.sources[GDP]["sha256"]]
        archive, = matched
        feed = out/"desk.jsonl"
        export(fred(archive, UNIT), feed)
    rows, source = read_feed(feed, as_of=as_of)
    # A maintained project assumption at the start of this retrospective run.
    params = dict(l1.parameters, alpha=.34)
    alternate = reference.solve("rbc", params, available_at="2015-01-01T00:00Z",
                                 source="Assumed capital elasticity for sensitivity", depot=depot)
    fit, checks = evaluate_rbc(alternate, rows, window=("2015Q3", "2024Q4"),
                               train_through="2019Q4", cutoff=END)
    fitted = out/"filter.json"
    pin = fit.save(fitted)
    if fit.card["level"] != 3 or fit.card["observations"] != 18:
        raise ValueError("Unexpected project fit")
    study = editions.project(name="desk-growth", version="1", country="US",
        method="Fixed posterior on first releases", unit=UNIT, sample="2015Q3–2024Q4",
        cutoff=max([instant(base.available_at), *(r.ingested for r in rows)]), available_at=as_of,
        sources=dict(feed=source, reference=base.digest, benchmark=l1.digest, filter=pin),
        parameters=dict(model_family="growth_filter", period="quarter", alpha=params["alpha"],
                        posterior=fit.diagnostics["posteriors"]), diagnostics=fit.diagnostics["identification"],
        validation=checks, limitations="Retrospective calendar. Synthetic wages and asset payoffs.",
        results=dict(covariance=fit.diagnostics["covariance"], provider_cutoff=END))
    path = out/"study.json"
    restored = editions.load(path, as_of=as_of, name=study.name, digest=study.save(path))
    again = reference.load(fitted, as_of=as_of, name="rbc", parameters=params, digest=restored.sources["filter"])
    first = restored.validation["forecasts"][0]
    forecast = reference_gdp.forecast(again, rows, as_of=first["origin"])
    if forecast["mean"] != first["mean"] or forecast["target"] != first["target"]:
        raise ArithmeticError("Prediction changed on restore")
    # This conditional exercise never supplies a realized label to the decision rule.
    return dict(levels=[l1.card["level"], base.level, restored.level], project=restored.digest, filter=pin,
                first=forecast["target"], origin=forecast["as_of"], prediction=forecast["mean"],
                rho=restored.parameters["posterior"]["flat"]["rho"], mae=restored.validation["mae"],
                ar_mae=restored.validation["ar_mae"], policy=fund(forecast["mean"]), flat=fund(0.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "pins", "output", "depot"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("market_data"))
    parser.add_argument("--feed", type=Path)
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args()
    result = transfer(args.records, json.loads(args.pins.read_bytes()), args.root, args.output,
                      as_of=args.as_of, depot=args.depot, feed=args.feed)
    print(json.dumps(result, indent=2, allow_nan=False))
