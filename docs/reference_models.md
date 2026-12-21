# Structural reference models

A researcher can reuse an equilibrium or a parameter posterior without adopting
another researcher's investment rule. [Phase 35](roadmap.md) separates the
model definition, its calibration, a verified solution and the state inferred
at a particular date. CE18 exercises these distinctions on three models.

The [US edition builder](us_editions.md) adds seven separately versioned
data and model records. A [transfer exercise](replication.md) pairs a
restored GDP filter with a new project clock, sample and decision rule.
The [model catalog](model_missions.md) also covers methods outside the
three Julia benchmarks.

## Run offline

The [catalog](../src/qfe_infra/economics/reference.py) requires only the base
installation. To solve a model, use a source checkout, the [CE1 Julia
environment](economics.md#ce1) and the econometrics extra. The GDP and survey
options read previously archived data. The example never downloads them.

```bash
.venv/bin/python -m examples.reference_models catalog
.venv/bin/python -m examples.reference_models hank
.venv/bin/python -m examples.reference_models aiyagari
.venv/bin/python -m examples.reference_models rbc
.venv/bin/python -m examples.reference_models rbc --fred "$GDP_GROWTH"
.venv/bin/python -m examples.reference_models hank --scf-root market_data/expansion/survey \
    --as-of 2026-12-15T05:37:00Z
```

Set `GDP_GROWTH` to the directory for the [CE14 first releases](empirical_validation.md).
The survey cutoff above applies to the original local copy. Set it to the time
you could have used your own [SCF edition](public_surveys.md). The [driver](../examples/reference_models.py)
writes a fresh directory under `outputs/reference_models`. Each directory
contains a local `model.json` and a separate `summary.json`. Keep the digest,
the study's inputs and any original data licenses with your research.

| Level | What to reuse | What changes |
| --- | --- | --- |
| L0 | `catalog()` lists the installed equations, units and scope. | A different specification needs its own verification. |
| L1 | `calibrate(name)` supplies reference parameters. `solve(name)` returns a checked numerical solution. | A revised policy rule or grid can invalidate the old solution. |
| L2 | A dated, reproducible reference fit or survey calibration can be built locally. | New estimates create new snapshots with separate identifiers. |
| L3 | A project can solve a custom household or macro calibration or estimate the GDP model on its own data. | Users maintain their own data, fitted models, mandates and account state. |

## Reuse a solution

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from qfe_infra.economics import reference

p = reference.calibrate("hank")
model = reference.solve("hank", p)
with TemporaryDirectory() as folder:
    path = Path(folder) / "hank.json"
    digest = model.save(path)
    saved = reference.load(path, as_of=None, name="hank", parameters=p, digest=digest)
    shocks = [p["shock"] * p["persistence"]**t for t in range(p["periods"])]
    impact = reference.household_response(saved, shocks)
    print(impact["change"])
```

The registry resolves installed implementations by name. The local JSON
artifact binds the card, parameters, units, numerical grid, tolerances,
source digests, solver versions, results and diagnostics. Timings and request
IDs stay outside its identity. The loader rechecks equilibrium conditions in
Python without starting Julia. Use a trusted copy and pin the digest separately.
An internal checksum alone cannot authenticate a file. A change in a pinned
source file requires rebuilding or returning to the original checkout.

For a user calibration, copy `p`, change a parameter such as `phi_pi`, then
call `solve("hank", p, available_at=timestamp)` with an explicit timezone.
Passing new parameters to `load` rejects a stale solution. For an explicit
family and method, `select(snapshots, name=..., method=..., as_of=...)`
chooses the newest eligible snapshot and rejects ambiguity. Make this
selection on the host. Expose only the chosen version to the research
program. An undated benchmark is an assumption for a controlled experiment.
It confers no evidence of historical model availability.

## Changing the research design

Phase 43 adds `reference.specification(name)` for parameter definitions,
units, defaults and source. For example, change `beta` to 0.961 on a copy of
`reference.calibrate("aiyagari")`. Pass it to `reference.solve` with
`available_at`, a `source` describing the assumption and an empty dictionary
as `resources`. The dictionary receives elapsed times, transfer sizes and
Julia allocation and memory measurements. Machine timings stay outside the
snapshot identity. The changed equilibrium cleared at 9.8539774 goods on
the 401-point EGM grid. The original discrete replication value only
applies to the original calibration. CE2 keeps two symmetric labor states
and normalized efficiency on its refinement grids. Changing technology,
preferences or risk requires a new solve.

The RBC solver accepts alternative production, discount, depreciation,
drift and noise parameters with the original CE6 integration grid.
`reference_gdp.estimate(..., window=("2024Q4", "2030Q4"))` selects an
explicit quarterly research calendar including the last possible target.
Omit it to retain the CE14 window. The window binds both refits and
forward filtering. A custom study is L3 even if the provider is FRED.
Only the pinned CE14 reference prefix with the original parameters and
calendar is eligible for the historical L2 label. The card uses the
provider clock, which can precede local receipt. The stored posterior
covariance orders persistence before the innovation standard deviation.

The loader also recognizes the complete source manifests at `a9feac3`
and repeats the numerical checks. Other source changes require rebuilding
or the original environment. See [lifecycle tests](../tests/test_model_lifecycle.py)
for time, prefix and invalidation checks.

## Aiyagari and HANK

The [CE2](economics.md#ce2) snapshot retains the savings policy, values and
stationary probability at each wealth and income node. Julia solves for
capital. Python checks prices, resource feasibility, Euler conditions and
the stationary law, including a separate continuous-grid clearing calculation.
In the 401-point endogenous grid run, the capital gap was 6.64e-8 goods or
less against a 1e-6 tolerance. The stationary mass error was below 9.5e-13
against 2e-12.

[CE5](economics.md#ce5) supplies two overlapping cohorts with independent
retirement income and equity resale risks. The two-asset response applies the
sequence Jacobians to an announced vector of log monetary policy innovations.
At impact, the young choose saving under the current price and the next
realized return. The old receive the repriced inherited portfolio. Each
type's local cash MPC holds prices fixed. Each consumption change includes
the equilibrium response of prices, income and taxes. Units are goods,
except for the share position and the dimensionless MPC. Model time has
no direct calendar interpretation. The linear response is local to a
given set of binding constraints.

### An empirical income profile

The [2022 SCF](https://www.federalreserve.gov/econres/scf_2022.htm)
option uses the [normal income variable](https://www.federalreserve.gov/econres/files/bulletin.macro.txt)
`NORMINC` as a proxy for dispersion in endowments. In each age group
(25–54 and 65+), take 16 evenly spaced ranks from 10% to 90%. Each quantile
is the first value where cumulative survey weight reaches the requested
rank. Compute the five [implicate estimates](https://www.federalreserve.gov/econres/scf_faqs.htm)
separately and average them at each rank. Normalize the two profiles to
the CE5 cohort means of 0.7 and 0.3. The code assigns equal type weights,
pairs ranks across ages and raises discount factors from 0.91 to 0.98.
Those choices are assumptions. The survey identifies neither the earnings
transition nor the discount factors.

The pinned local edition covered 4,595 households. The ratios of the
90th to the 10th percentile were 8.021 and 11.917 in the two groups.
The model implied young households' cash MPCs of 0.513 to 0.534. The
SCF input supplies a cross-sectional shape only. These MPCs and policy
responses remain conditional model outputs. The exercise omits sampling
uncertainty, both tails and an empirical estimate of policy transmission.

For a 0.0001 innovation with persistence 0.5, the maximum error in individual
impact derivatives was 2.15e-9 against 1e-6. The comparison used opposite
nonlinear equilibrium paths. The largest Jacobian discrepancy was 3.17e-8
against 1e-5. Maximum budget, optimality and clearing residuals were below
1.65e-14 against 1e-9. Varying `--ranks` from 8 to 16 to 32 changed the
impact on output from −7.6381e-5 to −7.6507e-5 to −7.6562e-5 model
units. No bond constraint binds in these three stationary calibrations.
Two of eight types face that constraint in the original synthetic
two-asset benchmark. Income profiles can change which constraints matter.

## GDP posterior and filtered state

[CE18 GDP tools](../src/qfe_infra/economics/reference_gdp.py) use the
[CE14](empirical_validation.md) measurement model and first-release calendar.
With an archived set of observations `rows`, a typical study uses the following calls.

```python
from qfe_infra.economics import reference, reference_gdp

solved = reference.solve("rbc")
fitted = reference_gdp.estimate(solved, rows, as_of=training_cutoff, available_at=ready)
prediction = reference_gdp.forecast(fitted, rows, as_of=decision_time)
```

The solution contains one state-space representation per persistence value.
`estimate` computes the full posterior on the available continuous prefix
under two priors and checks it against direct Gaussian conditioning. Record
any delay between the training cutoff and the time the estimates became
usable. A subsequent call to `estimate` refits from the original priors.
`parameters` exposes dated posterior means for Phase 34. A forecast uses
the full mixture, replays the forward filter and returns the state, the
next quarter's mean and a 90% predictive interval. It fails if the original
training prefix changes. Future revisions cannot replace a locked first
value. `simulate` draws a parameter pair once and starts an independent
stationary path. Its output belongs to a synthetic experiment.

In the historical replay, 16 observations through 2018Q2 fixed the posterior
at 2018-07-28T04:00Z in provider time. Real-time local availability was not
observed. Under each prior, 25 restored forecasts from 2018Q4 to 2024Q4
agreed with a fresh CE14 fit and replay within 4.45e-16 percentage points
against 1e-10. Direct Gaussian and filter-based log evidence and weights
agreed within 3.56e-15 against 1e-8. The flat-prior mean absolute error
was 3.949 percentage points of annualized real GDP growth. See
[the paired comparison](empirical_validation.md) for uncertainty and
limitations. These published reference results carry no automatic
authority in a new investment project.

The offline checks used Python 3.12.3, NumPy 2.5.3, pandas 3.0.6,
SciPy 1.18.1, statsmodels 0.14.6, Julia 1.13.0 and JSON.jl 1.12.2.
[Regression tests](../tests/test_reference_models.py) cover reconstruction,
incompatible inputs, dated selection, filtering and historical prefix isolation.
