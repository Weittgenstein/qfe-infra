# Independent replication and project transfer

Phase 51 asks three questions. Which calculations agree with independent
benchmarks? What do the [US editions](us_editions.md) explain beyond
their calibration targets? Can another project replace inputs and recover
a decision from installed interfaces?

## Numerical and empirical controls

Start from the source checkout with the [econometrics and optional
specialist dependencies](getting_started.md#add-dependencies-as-needed).
The first run needs neither a data subscription nor Julia. The second
also uses the [Julia depot](economics.md#ce1), PyBLP and the four monthly
[French archives](empirical_pricing.md). Each flag works independently.
The [replication script](../examples/replication.py) checks tolerances
before printing JSON. PyBLP progress goes to standard error.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m examples.replication
.venv/bin/python -m examples.replication --julia --pyblp --french market_data/french_24
```

| Result | Independent calculation and acceptance | Scope |
| --- | --- | --- |
| [Stationary saving](economics.md#ce2) | Julia gave capital 7.417866 on the 100-node [QuantEcon grid](https://python.quantecon.org/aiyagari.html), within 0.001 of 7.4178. Dense forward iteration agreed with stationary masses within 2.7e−12, against a tolerance of 1e−8. | Partial numerical reproduction. The upper node holds 11.09% of the mass and excess supply is 0.00146 goods. A discrete policy can jump across the clearing point. |
| [New Keynesian system](structural_nk.md) | Substitution of the Phillips curve into the IS equation reproduced the policy-shock column within 1e−12. Direct Gaussian conditioning agreed with filtering and smoothing within 3e−14 on 24 observations. | Method check. In a 180-quarter simulation, a two-point posterior selected the generating scales over a high-variance alternative with mass above 0.999. This easy comparison gives no guarantee under close alternatives. |
| [Household transmission](heterogeneous_policy.md) | A quarterly policy innovation of 0.0001 decaying by half each quarter changed impact output by −0.00007458. The Jacobian path and half the difference of opposite nonlinear paths agreed within 4.2e−13 over 12 quarters, against 1e−8. | Method check on the specified synthetic economy. This perturbation leaves the distribution near steady state. |
| [US size and value spreads](professional_pricing_factors.md) | Reconstruct SMB and HML from six portfolio returns. Maximum errors over 738 months were 0.50 bp, below the 0.51 bp rounding tolerance. All 25 annual portfolio returns in each of 61 full years fell inside compounding bounds. | Partial historical reproduction using the same vendor's legs and factors, July 1963 to December 2024. Constituent selection and delistings upstream are outside this check. |
| [Demand](professional_io.md) | PyBLP recovered price sensitivity 1.25 and taste dispersion 0.65 with errors below 1e−10. Unit costs differed by at most 6.4e−11, against a 1e−7 tolerance. | Synthetic recovery on 32 paired markets, with exact exclusion by construction. The estimator never receives simulated costs or quality. |
| [Investment control](control.md) and [claims](professional_pricing.md) | A direct grid search of local certainty-equivalent growth gave the Merton weight 0.6. Discounted integration under Q gave USD 10.450584 for a one-year at-the-money call, within 2e−15 of the closed form and below the USD 1e−10 tolerance. | Analytic controls. No transaction costs or hedging error enter these benchmarks. |

These exercises reproduce selected numerical results and methods. None
reproduces an entire paper. The household and pricing comparisons share
some underlying data or assumptions with their references. For the
separate historical checks, see the [seven dated builds](us_editions.md#what-was-checked).
The comparison of [delivery assumptions](flagship_attribution.md)
also retests the fourth-cycle flagship without changing its baseline.

## A separate installed project

[Copy the transfer script](../examples/reference_transfer.py) to an
empty directory. Prepare a wheel from the **same checkout** as the
[US rebuild](us_editions.md#rebuild-locally) and install its econometrics
extra in the project's environment. The public PyPI 0.2.0 artifact
predates these APIs. The following commands assume an active project
environment and `directory` from the rebuild above. Set `checkout` to
the absolute path of the source tree. Keep the two output paths new.

```bash
work=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$work" "$checkout"
wheel=("$work"/qfe_infra-*.whl)
python -m pip install "${wheel[0]}[econometrics]"
cp "$checkout/examples/reference_transfer.py" "$work/"
cd "$work"
decision=$(date -u +%FT%TZ)
options=(--records "$directory/records" --pins "$directory/pins.json"
         --as-of "$decision" --depot "$checkout/outputs/ce-depot")
python -I reference_transfer.py "${options[@]}" --root "$checkout/market_data" \
    --output study > result.json
python -I reference_transfer.py "${options[@]}" --feed study/desk.jsonl \
    --output replay > replay.json
cmp result.json replay.json
cmp study/filter.json replay/filter.json
cmp study/study.json replay/study.json
```

The script solves and restores the L1 benchmark. It checks the L2 US
posterior against a separately held pin and reconstructs the equilibrium.
The project then sets capital elasticity to 0.34, solves again, and
refits both priors from 2015Q3 through 2019Q4. Its independent JSON Lines
reader takes dated observations with explicit units and vintage intervals.
The supplied conversion delays each release and its expiry by a day.
An alternative provider can supply the same schema directly via `--feed`.
The two local runs use the same underlying GDP series. They test a change
of feed and clock, with no second independent source of economic truth.

The L3 filter stores the provider-clock fit. The project record pins that
filter, its parent models, the new feed and the study's actual availability
constraint. Run the independent parameter, equilibrium and posterior checks
on restoration. Retain the output digests separately before future reuse.
The first forecast is regenerated from the restored filter at its original
information cutoff. The [transfer tests](../tests/test_reference_transfer.py)
cover delayed revisions, units, receipts and terminal surplus.

## From growth to a liability

The first L3 forecast was 1.8665% annualized growth for 2020Q1 at the
simulated provider cutoff of February 1, 2020 at 05:00 UTC. Posterior
mean persistence was 0.86853. Across 20 releases through 2024Q4, absolute
error averaged 4.978 annualized percentage points against 6.524 for AR(1).
The design changes several inputs together. It uses previously studied
releases, including the pandemic. The L2 and L3 files were built much
later. The following exercise illustrates a retrospective scenario.

The project assumes a wage index of 20 times the fourth root of
1 + forecast/100. Applying this function to the point forecast ignores
uncertainty in growth. The [income solver](../src/qfe_infra/control/income.py)
receives independent binary wage shocks of ±25% and equity returns of
−10% and +14% over one quarter. Initial wealth is 100, the cash rate
is zero, terminal debt is 90 and CRRA is 2 with a tangent below surplus
5. These preferences, returns and wage assumptions belong to the project.

The risky fraction increased from 0.196356 at zero growth to 0.196915.
A separate marginal utility check gave a residual below 1e−12. The
[settlement engine](../src/qfe_infra/control/market.py) bought fractional
shares at the next open and reconciled cash and risky assets under both
price paths. Adding external wages and subtracting debt reproduced all
four terminal surpluses to 1e−10 monetary units. This is a frictionless
funding exercise. The [flagship](flagship_attribution.md) tests separate
order, cost and execution rules.
