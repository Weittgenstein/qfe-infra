# Conditional risk prices and industry portfolios

Phase 46 asks whether the recent market return improves estimates of
monthly risk prices. It also tests a different proposition. Does a
discount factor scaled by the same state variable better explain
subsequent industry portfolio returns? Each comparison uses its own
loss. Both are offline research diagnostics.

## Reproduce the study

Use a source checkout with the econometrics extra. The first command
simulates measurement error. The second reads the four monthly ZIP files
in the [Phase 24 inventory](empirical_pricing.md). Neither downloads data.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python examples/conditional_pricing.py
.venv/bin/python examples/conditional_pricing.py --french market_data/french_24
```

The [US pricing reference](../src/qfe_infra/asset_pricing/conditional.py)
uses the [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
CRSP vintage 202610, July 1963 through December 2024. The archive
was assembled after the sample ended. Its revised history is unsuitable
as evidence of actual real-time availability. The reference identifies
this edition and its file digests separately from the assumed monthly
information lag. The methodology version is `us.pricing.v1`. A different
archive or study design requires a new fit.

```python
from qfe_infra.asset_pricing.conditional import us_pricing
from qfe_infra.asset_pricing.french import read_french

study = us_pricing(read_french("market_data/french_24"))
print(study.summary["risk_prices"])
print(study.tables["price_covariance"])
```

The [replication checks](../src/qfe_infra/asset_pricing/french.py)
compound monthly returns to the annual table and reconstruct SMB and HML
from six long-only legs. Market excess returns are taken directly from the
factor file. Subtract the monthly cash return once from each portfolio.
The 25 size and book-to-market portfolios enter the cross-sectional fit.
The 49 industries enter only their own beta regressions and evaluation.
The underlying stocks can overlap.

## Two passes and a lagged state

Let month t be the target. At the end of t−1 the latest available
observation is t−2 under the one-month publication gap. Fit each asset's
exposures by OLS with an intercept on the last 60 observable months.
Separately compute 60 monthly risk price vectors ending at t−2.
For each month u regress realized training excess returns on the betas
estimated over u−60 to u−1, with zero intercept.

* The market model uses the mean of its 60 market prices of risk.
* The constant model uses the mean prices for all three factors.
  They are constant within a given forecast and change at each refit.
* The conditional model regresses each of the same 60 three-factor price
  observations on an intercept and the trailing 12-month arithmetic mean
  of market excess returns ending at u−2. Evaluate the prediction at
  the market state ending at t−2. A constant training state leaves the
  conditional estimate unidentified.

Every prediction is the inner product of industry betas and forecast
prices. The [tests](../tests/test_conditional_pricing.py) check the
stacked SVD against separate regressions at zero, one and three months
of publication lag and compare the first two models against Phase 24.
A gap in a particular industry's history invalidates its entire beta
window. Only complete target dates across assets and models enter paired
scores. The gap above consumes 121 months including the estimation
windows. Another 12 dates fail the complete-panel rule, leaving 605 of
617 candidates. The maximum training cross-sectional condition number
was 4.02. A well-conditioned design can still contain noisy betas.

The primary loss is the root mean square of the 49 time-averaged
pricing errors. Monthly RMSE pools all matched observations. Both
are in basis points per month below.

| Model | RMS pricing error | Monthly RMSE |
| --- | ---: | ---: |
| Market | 20.522 | 682.082 |
| Constant | 24.699 | 682.492 |
| Conditional | 27.823 | 694.389 |

### Uncertainty under refitting

Unlike a resampling of a fixed loss path, each of 399
[circular block draws](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)
resamples the joint raw monthly panel, including missing observations.
Use 24-month blocks, seed 4601. Rebuild both passes, state variables
and scoring sets. A draw without a fit or enough scores stops inference.
Take the empirical 95th percentile of the largest absolute deviation
from the original estimate across the four declared contrasts as the
common half-width. The simultaneous bands approximate joint uncertainty
under a stationary block design. They exclude later model searches,
structural changes and uncertainty about revisions.

| Difference | Change in monthly bp | Approximate simultaneous 95% band |
| --- | ---: | ---: |
| Constant less market, pricing | +4.177 | [−8.963, +17.318] |
| Conditional less constant, pricing | +3.124 | [−10.016, +16.264] |
| Constant less market, RMSE | +0.411 | [−12.729, +13.551] |
| Conditional less constant, RMSE | +11.897 | [−1.243, +25.037] |

The constant model's mean risk prices were 56.40, 14.60 and 28.52 bp
for the market, SMB and HML. The report retains their refitted covariance
and separate percentile intervals. Weak identification and the norm
of near-zero pricing errors can invalidate ordinary bootstrap asymptotics.
There is no clear evidence of a gain from conditioning in this design.

Following the simulation question in [Shanken and Zhou](https://www.nber.org/papers/w12055),
the synthetic study varies exposure dispersion, idiosyncratic noise
and an omitted expected return aligned with the style loading. It uses
50 independent 240-month paths, eight training and eight evaluation
portfolios, and 99 refits per path. The target style premium is 30 bp.
At unit dispersion and 1% monthly noise, its mean error was −3.15 bp.
At 0.15 dispersion and 4% noise this became −16.38 bp. Adding an
omitted 10 bp times the standardized style rank moved the latter
error to −2.39 bp. The respective percentile intervals covered 49,
50 and 50 paths. In the last two cases mean widths exceeded 240 bp.
Such coverage conveys little precision and cannot identify the source
of a premium. This small experiment checks sensitivity to the specified
return law. No bias correction is inferred.

### Discount factor moments

Fit a normalized [linear SDF](../src/qfe_infra/asset_pricing/moments.py)
with two-step GMM and 11 Bartlett lags on the training portfolios.
The alternative includes interactions of all three factors with the
lagged state standardized using training observations only. Freeze
slopes, state normalization and factor means at December 2000 after
437 training months. Leave January 2001 for publication. Score the
Euler products on 287 subsequent complete industry months.

The linear and scaled training J statistics were 52.25 (22 degrees
of freedom) and 33.11 (19). Both would reject at the nominal 5% level
under the maintained GMM assumptions. The RMS industry mean Euler errors
were 53.71 and 83.55 bp. These unconditional moments with scaled factors
require no claim of a positive pricing kernel in every state. The exercise
does not estimate tradable excess profits or adjust for costs.

## Replay with multiple vintages

Call `vintage_pricing(vintages, as_of=cutoff)` for genuinely timestamped
snapshots. A `Vintage(known, training, held, factors)` contains excess
returns and the factors, market first, on aligned UTC month-end labels
with a fixed start and ordered columns. Each snapshot is a complete
replacement history. The fitting clock is the preceding month-end
label at 00:00 UTC. Receipts after it enter later decisions only.
The latest eligible history must contain the required input month.
A missing vintage removes that forecast. Scoring uses the first
nonmissing value received for each target asset as of the evaluation
cutoff. The common date's receipt records when its last observed label
arrived. No bootstrap is applied to this sequence of revised panels.
A [synthetic revision test](../tests/test_conditional_pricing.py)
changes exposure estimates after receipt and leaves prior forecasts and
first scores unchanged. The US comparison above has one historical vintage.
