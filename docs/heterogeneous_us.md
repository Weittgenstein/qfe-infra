# CE25B · US household reference calibrations

How much of the wealth distribution survives a calibration to average
holdings? The [US comparison](../examples/us_households.py) uses the
[2022 SCF](https://www.federalreserve.gov/econres/scf_2022.htm) to set
a few targets and measures discrepancies on quantiles excluded from the
fit. All choices and policy responses are simulated. The three models
have separate units, objectives and discount factors.

## Reproduction

Use the existing [summary and replicate archives](../examples/us_survey.py).
Choose a cutoff at or after the later local receipt. The comparison reads
them offline. This command reproduces the local study, whose later receipt
was 2026-12-21 05:25:16.761523 UTC.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/us_households.py \
    --as-of 2026-12-21T05:26:00Z --comparison-rate=-.00951695628035365
```

The result contains the survey metadata, a reference run and a second
project run. To change only persistence using the installed Python API,
pass the same survey moments to both specifications. Carry the archive
digests, cutoff and calibration time with the results. The [calibration
function](../src/qfe_infra/economics/us_households.py) accepts a project's
moments and assigns no official reference status to a fit.

```python
from qfe_infra.economics.us_households import calibrate_us
from qfe_infra.economics.us_survey import scf_moments

data = scf_moments("market_data/expansion/survey", as_of="2026-12-21T05:26:00Z")
reference = calibrate_us(data["moments"], uncertainty=data["uncertainty"])
project = calibrate_us(data["moments"], persistence=.85)
for fit in (reference, project):
    print(fit["hank"]["response"]["output_change"][0])
```

## Identification and timing

The [SCF estimator](../src/qfe_infra/economics/us_survey.py) uses 4,595
households, five implicates and 999 replicate weights. Dollar amounts refer
to the pinned edition in 2025 dollars. Ratios use means across implicate
estimates. Positive normal income among ages 25–54 gives a standard deviation
of log income of 0.88152. The study treats all dispersion as persistent labor
risk. Permanent differences, household composition and age effects can
also produce this dispersion. The resulting risk and precautionary savings
may be too high.

Annual persistence 0.9136 comes from the US wage estimate in Table IV
of [Flodén and Lindé (2001)](https://martinfloden.net/files/Floden%20M%20-%20Linde%20J%20-%20RED%202001.pdf#page=16).
Transferring a historical wage estimate to household normal income is an
assumption. Annual models use five efficiency states. The quarterly model
uses three and takes the fourth root of annual persistence, holding
unconditional log dispersion fixed. All three impose risk aversion 2.
The default effective annual real rate of 1% is an assumption for pensions
and portfolios. The alternative −0.951696% is a sensitivity input from a
2011–24 historical return calculation. A realized return cannot establish
the steady natural rate.

| Model | Target and interpretation | Local result |
| --- | --- | --- |
| [Annual Aiyagari](heterogeneous.md) | Use mean net worth divided by mean normal income (8.06584) as K/w. Solve the Cobb–Douglas wage equation first with capital share 0.33 and depreciation 0.05. | Annual discount 0.952930, endogenous net return 1.10646%. Asset and goods residuals below 1e−9 goods with 201 nodes up to 240 goods. |
| [Quarterly HANK](heterogeneous_policy.md) | Multiply mean transaction balances and retirement accounts relative to annual normal income (0.46860 and 1.38215) by four to set liquid and locked claims per quarter of steady output. | Quarterly discount 0.964105, mean cash MPC 0.51764. A 0.0001 quarterly policy innovation decaying by half reduces impact output by 0.00007187. Opposite paths of size 1e−5 verify derivatives within 2.2e−9. |
| [Annual life cycle](heterogeneous.md#finite-lives-and-two-investable-assets) | Use normal income at ages 65+ divided by that at ages 25–64 (0.82625) as an assumed pension replacement rate. Start at 25, retire at 65 and consume all assets at 95. | At age 64 surviving households save 7.985 average working incomes including assets carried over. Peak mass at the numerical ceiling was below 2e−6 across ages with 321 nodes up to 320. |

The HANK grid has 81 liquid and 13 pension nodes. The real gross rate is the
fourth root of the annual gross rate. A negative comparison rate retains
positive gross returns and a positive total pension payout. At that rate,
the fitted quarterly discount is 0.966958 and the output derivative moves
from −0.71875 to −0.72583. In the separate life-cycle experiment, age-64
saving falls to 5.313. The latter experiment assumes a fixed annual discount
of 0.96 and the risky return menu in CE22. Survival uses the
[SSA 2022 period table in the 2025 Trustees Report](https://www.ssa.gov/oact/STATS/table4c6_2022_TR2025.html).
Sum survivors of both sexes from equal birth cohorts at ages 25, 35, …, 95.
Take the tenth root of successive ratios within each decade. Survival from
25 to 65 is 0.83158. This period schedule omits future mortality improvements.

## Empirical and numerical limits

The survey covariance enters a delta-method standard error for each ratio,
including numerator-denominator covariance. Refit at plus and minus one
standard error, holding all other targets fixed. These are sensitivities
along one coordinate. Full uncertainty would require joint propagation and
assumptions about the parameters imposed from outside the survey.

| Perturbed target | Standard error | Result at lower target | Result at upper target |
| --- | ---: | ---: | ---: |
| Net worth / normal income | 0.15327 | Annual discount 0.95105 | 0.95476 |
| Liquid balances / normal income | 0.01944 | Quarterly discount 0.96367 | 0.96452 |
| Retirement income / working income | 0.03352 | Age-64 saving 8.216 | 7.742 |

**The median comparisons reveal large discrepancies.** Divide observed
quantiles by mean annual normal income. For net worth the observed median
ratio is 1.462. Aiyagari produces 5.056 and the life-cycle model 1.895.
For liquid balances HANK gives 0.00188 versus 0.05958. At the 90th
percentile HANK gives 1.688 versus 0.883. Nonnegative saving excludes
debt, and liquid balances, pension claims and productive capital map only
approximately to household assets. The life-cycle comparison also assumes
constant births, excludes ages outside 25–95 and weights simulated ages by
survival. The unmatched moments come from the same survey as the targets.
[Tests](../tests/test_us_households.py) perturb them without changing any
fit or policy. No independent time sample is available here.

Changing only annual persistence to 0.85 and refitting gives annual and
quarterly discounts of 0.95598 and 0.95559. The monetary response becomes
−0.00007392, while the mean cash MPC falls to 0.26767. The two calibrated
discounts absorb changes in risk. The result demonstrates substantial
sensitivity in household behavior even with identical aggregate targets.
