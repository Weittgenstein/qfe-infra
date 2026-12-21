# Dated US references

Which result could a researcher reuse on a given date? The
[edition API](../src/qfe_infra/economics/editions.py) separates the
observation window, the last local input receipt (`cutoff`), the time
the host makes the result available (`available_at`) and the reader's
decision date (`as_of`). The reader supplies a digest kept separately
by the host. No edition can authorize an action.

## Rebuild locally

Use the [Julia environment](economics.md#ce1) and econometrics extra.
The [builder](../examples/us_editions.py) reads four FRED archives,
two [SCF archives](calibration_inputs.md) and the four monthly ZIP files
in the [French inventory](empirical_pricing.md). It checks each archive
digest. The American GDP series lives under `market_data/economic`.
PCEC96, PCEPI and FEDFUNDS live under `market_data/expansion/macro_sec`.
The inputs and derived editions stay on the host.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
issued=$(date -u +%FT%TZ)
directory=$(mktemp -d)
.venv/bin/python -m examples.us_editions --issued "$issued" \
    --french-received "$issued" --output "$directory/records" > "$directory/pins.json"
```

This example conservatively dates the French files at inspection because
the local copy lacks a receipt. Use the actual receipt if independently
known. Preserve the pins outside the writable model store. A matching
digest establishes identity relative to that trusted record. Provenance
and the choice of issuance time still require host review. The format
contains data only. The recorded package versions and selected module
digests help investigate drift. Retain the source revision and dependency
environment for an exact rebuild.

```python
from qfe_infra.economics import editions

def inspect_gdp(directory, pins, decision):
    pin = pins["us_rbc"]
    record = editions.load(directory / "us_rbc.json", as_of=decision, digest=pin,
                           name="us_rbc", unit="percent q/q SAAR", country="US")
    return editions.restore_rbc(record, digest=pin, as_of=decision)
```

Restoration rechecks the equilibrium, observation count, covariance
and posterior mass. The nested filter dates its fit by the historical
provider clock and uses the flexible calendar introduced in
[Phase 43](reference_models.md#changing-the-research-design). The L2
designation belongs to the independently versioned edition. Apply the
outer availability condition before any use in a new project. Historical
replays inside the study cannot establish earlier access to the edition.

## What was checked?

Each design below starts at version 1.0. A change of data vintage,
specification or target requires a new reference decision. Projects can
use `editions.project` for their own named L3 record. This records a
fit and its evidence without assigning a US reference identity. Use the
original solver and a separate numerical check when restoring project data.

| Edition | Inputs and method | Comparison outside the target |
| --- | --- | --- |
| us_households | [2022 SCF](calibration_inputs.md), five implicates and 999 bootstrap replicates | The share with debt is 77.42835%, within 0.05 percentage points of 77.4% in [Federal Reserve Table 4](https://www.federalreserve.gov/publications/files/scf23.pdf). This checks a published statistic on related data. |
| us_aiyagari | Annual capital clearing with idiosyncratic income | Median wealth divided by mean normal income is 5.056 against 1.462 in the survey. |
| us_hank | Quarterly liquid saving, pension claims and a policy rule | Median liquid balances divided by annual normal income are 0.00188 against 0.05958. |
| us_lifecycle | Annual age profile with period survival probabilities | Median wealth divided by mean normal income is 1.895 against 1.462. |
| us_rbc | Fixed-labor quarterly production model and a finite posterior over productivity shocks | First GDP releases against a frozen AR(1), below. |
| us_nk | [Three shocks](structural_nk.md), quarterly consumption growth, inflation and the funds rate | 24 joint releases against a frozen VAR. All three paired intervals include zero. |
| us_pricing | [Conditional factor prices and SDFs](professional_pricing_factors.md), one retrospective US vintage | 49 industry portfolios separate from the 25 size and book-to-market portfolios used for fitting. |

[Household diagnostics](heterogeneous_us.md) include imposed parameters,
one-standard-error target perturbations and untargeted comparisons from
the same cross section. There is no independent time sample for those
three household fits. The rate sensitivity uses the geometric annual
real return from January 2011 through December 2024 at the March 2025
vintage. Reinvest monthly at the preceding month's annualized funds rate
divided by twelve and deflate by the PCE price index. Compounding directly
and adding log returns agree within 1e−12 at −0.95170% a year. This
sensitivity ignores access costs and differences between a policy rate
and a household deposit rate.

## First GDP releases

The [GDP exercise](../src/qfe_infra/economics/us_macro.py) uses
[real GDP growth](https://fred.stlouisfed.org/series/A191RL1Q225SBEA)
in annualized percentage points. The early part of the archive includes
a common backfill through 2014Q2. Begin in 2014Q3, freeze weights and
AR coefficients after 22 quarterly observations through 2019Q4, and
refilter on each subsequent first numeric release. The information
cutoff is March 31, 2025 at 23:59:59 UTC. The AR includes an intercept
and uses the same releases. The [CE14](empirical_validation.md)
controls cover Gaussian likelihood and covariance conditioning.

With the flat prior, mean persistence was 0.86414 and mean shock scale
0.002240. The maximum likelihood persistence was on the grid edge at
0.96. The 20 releases through 2024Q4 gave MAEs of 4.955 and 6.034 for
RBC and AR respectively. A paired circular bootstrap of the absolute
loss difference (four quarters per block, 2,000 draws, seed 2501) gave
−1.079 with a 95% interval of −2.934 to +0.098. Only 11 of 20 realizations
fell inside the central 90% predictive intervals. Short samples, pandemic
shocks, grid sensitivity and previous use of these releases limit
inference. The comparison leaves predictive superiority unresolved.
