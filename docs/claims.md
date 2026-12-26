# Research facts and scientific claims

A policy experiment can converge and still miss the requested rate. A fitted
coefficient can replicate while the report names the wrong covariance estimator.
Keep the structured answer next to the code and data needed to reproduce it.
Inspect `inputs.provenance` for counts by series, role and method. One series
can mix observed, filtered, estimated and assumed values in identical units.
These labels come from the study and require review against its sources.

## Check a stated tolerance

This controlled example uses one synthetic observation. The experiment targets
the change in the realized nominal rate in basis points on impact. For target
$t$, result $r$ and absolute tolerance $a$ in the same units, the check is
$|r-t| \le a$. Retain the unrounded values. Agreement with the target says
nothing about whether the shock was exogenous in historical data.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from qfe_infra.claims import research_record, save_record, target_check, verify_report
from qfe_infra.integration import Information, Observation, Quantity

def study():
    at = "2025-01-01T12:00Z"
    rate = Quantity("bp", "quarter", "rate", "households", "nominal", "scenario")
    observed = Observation("economy", "rate_change", rate, 24.85, at, at, at,
                           "synthetic-path", "estimated", "conditional equilibrium")
    test = target_check(observed.read(rate), target=25, tolerance=.01,
                        unit=rate.unit, horizon="impact")
    return research_record(Information(at, (observed,)), question="Was the target met?",
                           entrypoint="study", specification={"period": 0},
                           facts={"nominal_change": test}, pending=["Review identification"])

with TemporaryDirectory() as folder:
    path = Path(folder) / "partial.json"
    pin = save_record(path, study())
    report = json.loads(path.read_text(encoding="utf-8"))
    verify_report(report, study(), pin=pin)
    assert report["status"] == "partial"
    assert not report["facts"]["nominal_change"]["met"]
```

The [record](../src/qfe_infra/claims.py) detaches JSON data from mutable study
objects. Supply every observation used, its [release and receipt](integration.md),
a reproducible entry point, controls and parameter choices, and the assumptions
that require judgment. Keep the code revision, dependency lock and source files
in a separate local archive. The digest commits to the dated inputs. It cannot
detect a variable the analyst chose to hide. Keep the pin with the reviewer,
outside the report. Use a new filename for a completed study. Single-file
publication requires a local filesystem with hard links. For tabular results
use the record as the summary in [save_tables](../src/qfe_infra/reports.py).

A trusted caller recomputes the record. The comparison checks all fields exactly
under the same environment. For independent numerical results declare tolerances
beforehand and save their errors as separate facts. A completed calculation can
fail a tolerance. An unfinished one lists pending work. Neither status grants
trading authority. Free text, causal identification and appropriate decision
rules remain subject to review.

## Check a panel specification

With the econometrics extra, use `iv_record` on a dated panel of named
observations. The following call assumes `inputs` is an `Information` instance
with one or more releases for each selected variable, firm and quarter.

```python
from qfe_infra.claims import iv_record

def demand(inputs):
    return iv_record(inputs, question="What is the price elasticity?",
                     outcome="log_quantity", endogenous=["log_price"],
                     instruments=["log_input_cost"], controls=["log_income"],
                     effects=["entity", "period"], clusters=["entity", "period"],
                     start="2015-01-01T00:00Z", end="2024-12-31T23:59Z",
                     assumptions=["Input cost affects demand only through price"])
```

The latest eligible publication wins within each inclusive period window.
A withdrawal or partial cell fails. Entirely absent firm-quarters are outside
the supplied panel. Compare the returned row keys with the intended population
to diagnose sample selection. The explicit fixed-effect dummies use one
omitted category per axis and an intercept. Two-way clustering uses the
[2SLS estimator](../src/qfe_infra/econometrics/causal.py) with its small-sample
adjustment. Few clusters and an indefinite covariance matrix warrant caution.
The first stage measures relevance. Exclusion requires an economic argument.

The [test](../tests/test_claims.py) recovers the coefficient separately on
a balanced panel. Demean by firm and quarter, adding back the grand mean.
Project the instrument off the remaining controls to obtain $z_\perp$.
With one instrument and one endogenous regressor, the just-identified moment
gives $\hat\beta=z_\perp' y / (z_\perp' x)$. This check covers the slope.
The reported covariance still needs its own reference. Try deleting one year
of observations while leaving the stated selection unchanged, then changing
only the cluster dimension. Recompute and compare the resulting facts.
