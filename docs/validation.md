# QFE Infra · Validation record

[Roadmap](roadmap.md) · [Run the current checks](publishing.md#validation) · [Bar replay](#native-bar-replay) · [Consolidation](#consolidation) · [December 15](#december-15) · [December 14](#december-14) · [December 13](#december-13) · [December 12](#december-12)

These entries record local and hosted checks starting in December 2026.
Read each result in the context of its revision, hardware, data and permissions.
Test counts belong to individual runs. A later run may cover different cases.

## Contributor workflow and test discovery

**January 1, 2027, WSL Ubuntu.** These local checks cover the community
changes after [0.4.0](#public-release-040). The package checks used Git
tree `c6917b2f479f66bbb6deb0dc5bcbbc72f87130cd` before this record.

- A fresh local clone with Python 3.12.3 and `.[ml,test]` passed the 131
  [initial checks](../README.md#contributing). A disposable Git exercise
  started from a fork behind the target. The target's DCO checker caught
  an unsigned earlier commit despite a signed tip. It accepted both
  commits after sign-off and checked the merge when the target advanced.
  These tests used synthetic identities and local remotes.
- On Python 3.12.3 the [core workflow](../.github/workflows/core.yml) passed
  2,408 tests in 395 seconds with zero skips. An initial restricted run
  skipped 11 MCP checks. The complete run used a clean environment with
  local socket pairs available. The workflow excluded 48 named files and
  deselected one Julia example. Statsmodels emitted 121 pandas deprecation
  warnings. Hosted runtime remains unmeasured.
- Discovery covered 205 files, including all 67 in the previous selection.
  Comparing collected test IDs showed that only the old workflow selection
  test was replaced. Its replacements exercise the actual shell commands
  against temporary modules that pass, fail or skip.
- Python 3.11.16, 3.12.3 and 3.13.15 each passed 201 distribution checks.
  Each direct wheel matched its rebuild from the source archive. Checksums,
  strict Twine checks and isolated CLI and API smoke tests passed. The
  source archives included the shared instructions and engineering template.
  Neither archive format contained the local instruction override.

The test selections overlap. This was a local rehearsal with cached
dependencies. It did not exercise a hosted fork PR, the full integration
suite, an external inference service or publication.

## Public release 0.4.0

**December 26, 2026.** [GitHub Release v0.4.0](https://github.com/Weittgenstein/qfe-infra/releases/tag/v0.4.0)
and [PyPI 0.4.0](https://pypi.org/project/qfe-infra/0.4.0/) came from
`bb452cd1dfed7fb43ea1f21f6fcd48281a638b6b`. The five GitHub assets matched
the [prepared files](https://github.com/Weittgenstein/qfe-infra/actions/runs/51936608849).
The SHA-256 of `SHA256SUMS` was
`23a34c688c342f6bed7b25d23d69f52501ae27fba0a9c0cd25a1585205163557`.

The [upload succeeded](https://github.com/Weittgenstein/qfe-infra/actions/runs/51937512461)
but the first readback timed out. A [verification-only run](https://github.com/Weittgenstein/qfe-infra/actions/runs/51937884664)
passed against the original manifest without a second upload. The PyPI
wheel and source archive matched the GitHub downloads byte for byte.
On Python 3.12.3 the installed CLI and API agreed, the source installation
matched the wheel's 344 package files and both providers reproduced the
36-quarter synthetic flagship report. Later checkout changes require their
own checks even when the package version is unchanged.

## Local preparation of 0.4.0

**December 26, 2026, WSL Ubuntu, x86-64.** This check used Git tree
`afd2b61e0f428d3bc4cb44634d75ed485d56b6a5` on top of `6e8be43`,
before this record. The [0.4.0 notes](../CHANGELOG.md#040) describe the
changes since 0.3.0. These checks preceded the separate
[public build and verification](#public-release-040).

### Packaging and compatibility

* The local [Core command](../.github/workflows/core.yml) and skip guard
  passed 790 cases on Python 3.12.3 with one OpenBLAS and one OpenMP
  thread. Core deliberately omits one Julia-dependent example. A separate,
  overlapping set of 254 distribution, tutorial, namespace and policy
  project tests passed. Neither selection skipped a case. The
  [full regression](#final-implementation-checks) and [synthetic client
  sessions](agent_research_review.md) belong to earlier builds. This
  preparation changed only the version literal in the Python implementation.
  It did not rerun the full suite or contact inference services.
* Python 3.11.16, 3.12.3 and 3.13.15 each passed 197 distribution tests.
  Each direct wheel matched a rebuild from its source archive. File
  inventories, SHA-256 checks, Twine 7.0.0 strict checks and installed
  CLI and API checks passed. Setuptools was 79.0.1 on 3.11 and 84.2.1
  on the other two. The citation passed the CFF 1.2.0 schema check.
  Across all three wheels the 344 package files matched the source tree.
  A separate 3.12 installation from the source archive matched those files.
* Each fresh environment first installed the [public 0.3.0 wheel](#independent-installations)
  and then upgraded to the local 0.4.0 wheel using cached dependencies.
  The demo still produced USD 100,798.70 and one fill. An old fill pickle
  loaded under both module names. The base installation found the two
  HANK models and reported the missing solver dependency. After installing
  the econometrics extra, all three environments verified the original
  digests of three snapshots produced with 0.3.0 and Julia. That check covers
  CE5, Aiyagari and RBC. It does not establish that a study bound to a
  previous package digest can resume. The offline 3.13 environment used
  wrapt 2.6.0.dev1 as a transitive dependency of the extra.

### Installed research checks

* On each Python version, the [flagship](../examples/monetary_policy_to_execution/README.md)
  ran from the source distribution in a separate directory with the
  generator removed after data export. The stock reports from JSONL and
  CSV agreed byte for byte at 16 and 36 quarters. The standard-library
  verifier checked 15 decisions and 107 fills at 16 quarters. At 36 quarters
  the SHA-256 digests of the stock, dynamic and protected reports matched
  the [earlier runs](#independent-installations) on the corresponding
  Python version.
* On Python 3.12.3, installing the [policy project's requirements](../examples/policy_to_portfolio/requirements.txt)
  kept the checked wheel. The independent verifier checked six simulated
  accounts. The standalone [policy experiment](policy_experiment.md)
  reached 25.000000000002 bp against a 25 bp quarterly impact target
  with a tolerance of 1e−6 bp. The [calibration transfer](calibration_transfer.md)
  and [16 numerical comparisons](verification.md) ran from the same source
  archive. These are synthetic controls. No historical study or live account
  was evaluated for this release preparation.

## Sixth cycle

**December 26, 2026, WSL Ubuntu, x86-64.** The first candidate used
`src/qfe_infra` tree `0cdec29966e9d24311c9da0f3d5aa0f605084dd4`.
The five public release files remain unchanged. Local development builds
retain the 0.3.0 version. Identify the build by its digest or source tree.
See the [architecture review](cycle_six_review.md) and the
[external observations](agent_research_review.md). Test counts overlap.

### Initial regression

With one OpenBLAS and one OpenMP thread, `.venv/bin/python -m pytest -q`
on Python 3.12.3 passed 3,180 cases, zero skips. This included 17 PostgreSQL
16.16 tests using a separate disposable `quant_test_*` database on a private
Unix socket with TCP disabled. The cluster was stopped after the run.
Specialist dependencies were supplied from an isolated local directory.
The overlapping Core command passed 787 cases with zero skips. It deselects
the one CE5 example requiring a Julia depot, included in the full run.
A later two-case stock sleeve extension and revised readings passed in a
109-case check alongside tutorial and packaging tests.

### Scientific checks

* The [policy study](policy_experiment.md) reached 25.000000000002 bp after
  inversion on the stated branch. A single rescaling missed the 1e−6 bp
  tolerance. The [transfer study](calibration_transfer.md) compared a
  synthetic donor and a dated US reference with a synthetic receiving
  institution. In the former, reversing the substitution order reversed the
  sign of one contribution. Neither experiment estimates a historical effect.
* An isolated Python 3.12.3 installation ran the seven cycle-six scripts
  for economic links, verification, policy experiments, calibration transfer,
  research design, recovery and settlement, plus the order audit and a
  [user extension](cycle_six_review.md#an-extension-outside-the-flagship).
  Eleven isolated processes outside the checkout loaded 122 distinct
  implementation modules whose source bytes matched the wheel. The two
  local research receipts survived a restart with two charged attempts.
  Compare JSON objects semantically when object key order changes.
* The standalone [verification script](verification.md) made 16 comparisons
  in seven areas. On the synthetic panel the largest absolute errors for
  coefficients and the two-way covariance were 4.22e−15 and 5.08e−15.
  The checkout adds the flagship as the eighth area. Tests perturb the
  timing, covariance correction and account postings. Shared model inputs
  and differing kinds of independent evidence are detailed in each check.
* The [replication command](replication.md) with `--julia --pyblp --french`
  used Julia 1.13.0, PyBLP 1.3.0 and a local historical archive. The synthetic
  macro path error was 4.12e−13 and the synthetic marginal cost error was
  6.31e−11. Over 738 monthly rows the largest SMB and HML differences were
  about 5e−5 in decimal units, with no annual mismatches over 61 complete
  years. That exercise reconstructs published factors from rounded data.
  It does not establish a historically investable strategy.
* The native Release build passed both CTest cases (`check_ticks` and
  `check_replay`). No native API or Julia solver changed.

### Independent installations

The archived 0.3.0 wheel has SHA-256
`a3a5dfe29c25a4fdcd5c0878aaa4c087210cd14d632704c1118c19e7b7307cca`.
Python 3.11.16, 3.12.3 and 3.13.15 each passed 197 distribution checks,
strict Twine checks, checksum verification, a fresh install and a forced
same-version upgrade from that wheel. Direct wheels matched builds from
their own source archives. Setuptools 79.0.1 on 3.11 and 84.2.1 on the other
two produced different generator metadata with identical package contents.
The first 3.12 candidate wheel has SHA-256
`d87d0941197287de12792fed5a96e52d69a3b6d6e5c4663d341ee73614f1738c`.

Old event pickles loaded after upgrade. With optional dependencies available,
312 implementation submodules resolved to the same objects under both
names in both import orders, including all 300 previously covered modules.
A second Python 3.12 installation produced CE5, Aiyagari and RBC snapshots
using the public wheel and Julia. The candidate loaded all three snapshots
with their original digests and checked their equations. An independent
source installation matched the wheel's 344 package files. The separate
policy study verified six accounts of 120 events each.

| Synthetic flagship, 36 quarters | Fills | Final NAV in USD cents |
|---|---:|---:|
| Stock portfolio, fixed operations | 347 | 14,452,162 |
| Dynamic operations only | 383 | 14,186,110 |
| Dynamic operations, optimized protection and execution | 288 | 13,965,858 |

The baseline JSONL and CSV paths produced identical reports within each
environment. All three configurations passed the standard-library verifier
outside the checkout. Across versions, some floating values differed by up
to 1.39e−16. Events and ledgers agreed exactly. The last comparison changes
multiple assumptions. It cannot isolate the effect of protection. These
are modeled accounts with the reference income grid.

### Final implementation checks

After freezing the client packages, we added the short CLI entry, revised
the search terms and clarified what a single asset rank can identify.
With the same test setup on implementation tree
`f4499c38cd2675e13bc34c5e53ac7439bba9617a`, the full suite passed 3,183
cases with zero skips, including the 17 database cases. Core passed 790
with no skips and the same one deliberate deselection. The verification
script with `--flagship` passed 17 comparisons across eight areas.

The three Python versions repeated the 197 distribution tests each,
the installation and upgrade checks, and the three flagship studies.
All 344 installed package files matched the implementation tree on every
version. Within each Python version the three study digests matched those
from the initial candidate. The final 3.12 wheel used in this comparison
has SHA-256 `c231f10298929695e1f1f4703994bc4b2967263c8160eced6bda94bb45baed1b`.
The external project checks and both import orders passed again. The
old RBC snapshot needs the econometrics extra even when reading the file.
An initial attempt on the minimal 3.11 environment lacked these dependencies.
With the extra, all three versions reloaded each of the three original
snapshots. No external client saw the later interface changes.

## Local preparation of 0.3.0

**December 21, 2026, Linux x86-64 under WSL.** The checks below used
Git tree `4b7011b9d1b1b974c141e5c7d13f9a41117c2542` on top of `5146ef9`,
before this record and the README thread settings. See the
[release notes](../CHANGELOG.md#030) for changes since 0.2.0. A public
release requires a fresh build from the reviewed merge commit and
[separate verification](publishing.md#production-releases).

### Packages and upgrades

- On Python 3.12.3 the [core workflow](../.github/workflows/core.yml)
  test command and skip guard passed with 642 tests. An overlapping run
  covering distribution, documentation, import compatibility and both
  policy projects passed 254 tests. Neither run skipped a case.
  The [full regression](#regression-and-independent-installation) belongs
  to the preceding development tree. This preparation did not repeat it,
  contact model services or rerun historical data studies.
- The [local distribution checks](publishing.md#check-a-local-build)
  passed 197 tests each on Python 3.11.18, 3.12.3 and 3.13.15. Each
  direct wheel matched its rebuild from the source archive. SHA-256
  checks, strict Twine 7.0.0 checks, fresh installs using cached
  dependencies, `pip check` and the installed API and CLI checks passed.
  Setuptools was 79.0.1 on Python 3.11 and 84.2.1 on the other two.
- On each interpreter a separate environment started with the cached
  [PyPI 0.2.0 wheel](#public-release-020) after checking its digest.
  After upgrading to the local 0.3.0 wheel, a trusted `FillEvent` saved
  under `quant_engine.event` loaded as the identical `qfe_infra.event`
  type with all fields intact. All seven demo metrics matched across
  the upgrade. On Python 3.12, with optional dependencies including
  PyTorch available locally, both import orders resolved all 300
  implementation submodules to the same objects in the installed wheel.
- A separate pip install from the Python 3.12 source distribution matched
  all 332 package files in the wheel byte for byte. The standalone
  [strategy tutorial](extensions.md) ended at USD 10,027.40.
  The citation passed the CFF 1.2.0 schema. The wheel description matched
  [the PyPI text](pypi.md) and rendered with ten HTTPS links using
  readme_renderer 46.0 and comrak 0.0.16.

### Installed research projects

The projects used synthetic inputs and scripts from the matching source
distributions outside the checkout. Removing the [flagship](../examples/monetary_policy_to_execution/README.md)
generator after creating the two feeds left byte-identical study reports
from JSONL and CSV. The standard-library verifier reconstructed 107 fills,
USD 49.07 in fees and USD 96,401.46 in final wealth over 16 quarters on
all three interpreters. The 36-quarter run on the upgraded Python 3.12
environment reproduced 347 fills, USD 191.51 in fees and USD 144,521.62
in final wealth. Installing the [standalone policy study](../examples/policy_to_portfolio/README.md)
extras on Python 3.12 kept the checked wheel. Its six ledgers passed the
independent audit.

### Six-account reproducibility

The separate [risk comparison](../README.md#six-account-study) ran on
Python 3.12.3 with NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1 and
scikit-learn 1.10.0. Both the published 0.2.0 wheel and the local 0.3.0
source install used the same dependencies and their own example scripts.
With `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, both produced **2,124
fills over 118 sessions**. The summary, cumulative returns, realized
attribution and six fill tables matched byte for byte. Reconstructing
final equity from 30 security contributions gave errors below USD 0.000001.
Returns, maximum drawdown and annualized volatility recomputed from the
equity ledgers agreed within `1e-10`.

Changing only the OpenBLAS thread count to 24 in the 0.3.0 run changed
the mean–variance account from 168 to 169 fills and its final equity
from USD 88,097.82 to USD 88,100.90. The other five fill tables were
unchanged. The host defaults reproduced the 24-thread result. The
[earlier 0.2.0 run](#version-020) recorded 2,123 fills in total.
That difference remains unexplained. The matched runs found no difference
between package versions on this example.

## Fifth cycle · Research models and project transfer

**December 21, 2026.** These local results apply to the development tree
based on `a9feac3` and the implementation at `78364b4`. The archived
source and distribution still use 0.2.0 metadata. The published wheel
from `4999b15` predates this work. See the [model index](models/transfer.md)
for the checks and assumptions by research question.

### Regression and independent installation

The primary host ran Linux x86-64, Python 3.12.3, NumPy 2.5.3,
pandas 3.0.6, SciPy 1.18.1, statsmodels 0.14.6, linearmodels 7.1,
arch 8.0.0, scikit-learn 1.10.0 and Julia 1.13.0. A temporary
dependency directory supplied QuantLib 1.44.1, CVXPY 1.10.0,
Clarabel 0.11.1 and PyBLP 1.3.0. Both the base environment and
the environment with those dependencies passed `pip check`.
The full run used the [database safeguards](datasets.md#tests-and-current-limitations)
and a disposable PostgreSQL 16.16 cluster with TCP disabled and its own
private Unix socket. Recreate those settings and the Julia depot before
running the commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$work/packages" .venv/bin/python -m pytest -q --junitxml="$work/results.xml"
.venv/bin/python -m pytest -q tests/test_{release,verify_workflow,dco,testpypi,publication}.py
```

The complete rerun passed 3,028 tests in 773.65 seconds, including
17 PostgreSQL tests, with no skips. After collection, the distribution
allowlist gained the flagship attribution script. The new parameterized
source check passed separately. Comparing both JUnit reports with fresh
collection accounted for all 3,029 cases. For three in-memory 13F ZIP
fixtures we compared member names and content digests because their IDs
contain creation timestamps. Checksums of implementation, example and
test sources were unchanged over the full rerun.

An earlier run had 3,012 passes and one failure. An implementation
edit during the run changed the package fingerprint between declaration
and replay. The experiment registry refused the changed environment.
All 18 experiment and CLI checks passed on repetition. The full rerun
used a fresh cluster and stable implementation sources. Both temporary
servers stopped. Counts from overlapping runs are separate.

The [Core workflow](../.github/workflows/core.yml) test command and
skip guard passed locally with 642 tests and no skips. The local
[distribution checks](publishing.md#check-a-local-build) passed 196 tests
on each of Python 3.11.18, 3.12.3 and 3.13.15. On each interpreter the
direct wheel matched the rebuild from the sdist. Checksums, strict Twine
checks and clean installation with cached dependencies passed. Both
flagship feeds produced identical studies for 16 quarters after removing
the generator. The independent verifier recovered 107 fills, USD 49.07
of fees and USD 96,401.46 at the end. Python 3.12 also passed the six
[policy accounts](../examples/policy_to_portfolio/README.md).

Under Python 3.12 the installed distribution resolved all 300 implementation
submodules to the same objects in both import orders. The top-level CLI
entry points are intentionally separate and each reproduced the DEMO ledger.
A separate checkout export of `a9feac3` generated Aiyagari, HANK and RBC
benchmarks plus a GDP posterior using 22 first releases. The new wheel
loaded all four with their original pins and reproduced the forecast at
2020-02-03 05:00 UTC exactly. Compatibility with other source revisions
remains subject to the [manifest checks](reference_models.md).

### Evidence and limits

* [Replication](replication.md) compares stationary distributions, impulse
  responses, conditional Gaussian estimates, household paths, US factor
  returns, demand, investment policy and derivative values. These are
  partial numerical reproductions and method checks. No entire paper
  was replicated.
* [Seven US records](us_editions.md) were built with a common host clock
  of 2026-12-21 05:44 UTC. The French files lack a receipt and use that
  same inspection time. A clean installed Python 3.12 project rebuilt all
  seven with identical digests. With the same as-of date, direct use of a
  delayed JSON Lines feed and a fresh conversion from the archive produced
  byte-identical L3 records, filters and results. The user clock was
  05:50 UTC. The decision exercise uses simulated incomes and asset returns.
* The [SCF covariance](calibration_inputs.md) combines five implicates
  and 999 replicates. A second calculation keyed by first-implicate ID
  reproduced mean net worth of USD 1,159,447.40 and its standard error of
  USD 25,017.31. Only the missing public replicate-weight archive was
  fetched for the build. The [untargeted household quantiles](heterogeneous_us.md)
  show substantial discrepancies.
* [Issuer data](professional_issuers.md) cover 322 filings for five
  issuers. Correcting a same-day JPM amendment raised annual matches
  from 447 to 451 out of 960 and added six observations at each horizon
  of the five-issuer comparison. All four-issuer scores and the input
  digest were unchanged. The AAPL dividend residual remains USD 24 million.
* [Rare exercise](professional_pricing.md) and the [empty sector case](model_audit.md#two-reproducible-stress-tests)
  address the two S8 stress failures. [Execution checks](professional_execution.md)
  include an analytic three-bucket optimum and 2,000 synthetic schedules.
  A partial TAQ day provides no direct observations of the parent orders.
* The [flagship intervention](flagship_attribution.md) preserves the
  original synthetic comparison. The [model missions](model_missions.md)
  separately report scripted controls, two local GGUF runs and host vetoes.
  SDK checks used local stdio. No external model inference, native-client
  revalidation, new sealed evaluation, brokerage action or publication
  was part of this run.

## S9 scientific library and implementation review

**December 21, 2026.** The [library review](library_review.md) used the
same implementation and Python environment as [S8](#s8-model-and-methodology-audit).
The two Python blocks in the [reproduction guide](library_comparisons.md)
ran from separate temporary wheel directories on the same host. The CE15
example used Julia 1.13.0 with JSON 1.12.2. All four comparisons used
synthetic data. No empirical cutoff applies.

| Independent calculation | Maximum absolute difference or decision | Acceptance criterion |
| --- | --- | --- |
| QuantEcon 0.13.1 policy iteration versus CE2 Python value iteration | Zero different choices in 800 states across four fixed capital values. Maximum probability difference 1.11e−15. | Identical policy at each node and stationary probabilities within 1e−10 |
| QuantLib 1.44.1 forward formula versus European option prices | 2.84e−14 currency units per share over 144 inputs | Below 1e−10 per share |
| SciPy SLSQP and CVXPY 1.10.0 with Clarabel 0.11.1 versus analytic weights | 3.48e−6 and 8.82e−8 respectively on four feasible problems. Both rejected the infeasible case. | Each weight within 1e−5 of its analytic value and rejection at a 49% sector cap |
| PyBLP 1.3.0 versus CE15 sensitivity and simulated costs and profits | 4.75e−14 across the coefficient, unit costs and profits per potential purchase | Below 1e−8 for each component in its own units |

The maxima are rounded to three significant figures. The optional PyBLP
branch ran in a 122-test selection. A final run combined that selection
with the S8 tests, removing duplicate files. All 677 tests in 50 files
passed with no skips in 94.41 seconds. The counts overlap. Use Bash with
`work` set as in the guide.

```bash
PYTHONPATH="$work/packages" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python -m pytest -q \
    tests/test_{reference_models,households,product_market,econometrics_panel,econometrics_causal,asset_pricing,issuer_forecast,corporate_valuation,integrated_expectations,integration_contracts}.py \
    tests/test_{investment_control,investment_protection,investment_execution,optimizer,derivatives_study,bar_contract,macro,research_labels,ml_dataset,lab}.py \
    tests/test_{qah,wake,integrated_mission,flagship,european,surface,curves,hjb,income,opportunity}.py \
    tests/test_{premia,option_account,revaluation,strategy_books,target_execution,taq_spreads,documentation,backtest,performance,datasets}.py \
    tests/test_{data_quality,tiingo,real_data_study,econometrics_time,econometrics_regression,advanced_models,pricing_moments,measurement,corporate_policy,demand}.py
```

Other candidates received a source or documentation review only. The
comparisons establish neither speed nor compatibility on other platforms
or Python versions. No remote model, market provider, account or holdout
was accessed. The project environment and dependency declarations were unchanged.

## S8 model and methodology audit

**December 21, 2026.** The [review](model_audit.md) used the development
implementation at `be4ec63` on Linux x86-64, Python 3.12.3, NumPy 2.5.3,
pandas 3.0.6 and SciPy 1.18.1. The seven review pages matched all 80
third-level headings in the corresponding model guides in order. The two
[synthetic stress tests](model_audit.md#two-reproducible-stress-tests)
reproduced the unused-category failure and measured interval coverage.
The existing tests below passed despite both limitations.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_{reference_models,households,product_market,econometrics_panel,econometrics_causal,asset_pricing,issuer_forecast,corporate_valuation,integrated_expectations,integration_contracts,investment_control,investment_protection,investment_execution,optimizer,derivatives_study,bar_contract,macro,research_labels,ml_dataset,lab,qah,wake,integrated_mission,flagship}.py
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_{optimizer,european,surface,curves,hjb,income,opportunity,premia,option_account,revaluation,strategy_books,target_execution,taq_spreads}.py
.venv/bin/python -m pytest -q tests/test_{documentation,backtest,performance,datasets,data_quality,tiingo,real_data_study}.py
```

The runs passed 308, 177 and 93 tests respectively with no skips. The first
two included the optimizer. The third included the new documentation check.
The [earlier studies](research_evidence.md) supply the historical
measurements and local model scores. This review did not repeat the full
regression, database tests, historical experiments or native client calls.

## S7 project identity and compatibility

**December 21, 2026, Linux x86-64 under WSL.** These local checks cover
the development checkout after [0.2.0](#public-release-020). The code and
tests came from Git tree `fa0ff184d966dad40471c3b424ee2c251cf17ffd` before
this documentation update. The checkout and the published wheel both report version `0.2.0`.
Use the [migration guide](publishing.md#moving-from-020-to-the-s7-checkout)
to distinguish them.

### Upgrade from the published wheel

In a disposable Python 3.12.3 environment we installed the cached PyPI
wheel after matching its [published checksum](#public-release-020). We
created the fixtures below, replaced the wheel by local file path and
started a fresh interpreter. All inputs were synthetic. The checks used
the same dependencies on both sides of the upgrade.

| Check | Result |
| --- | --- |
| Python identities | The earlier `BacktestConfig` pickle loaded as the current class. In a separate comparison with the tagged source, all 15 public submodules exposed on initial import remained accessible. In both import orders, each of 276 implementation submodules resolved to one object under the two names. |
| [Forecast archive](../src/qfe_infra/ml/archive.py) | A ridge model used `REV_5` and `MOM_20` on two symbols over 60 sessions. Training and validation ended on sessions 30 and 45. With a one-session horizon and refits every five sessions, the three archived folds passed the audit. All 30 forecasts matched a fresh fit exactly. |
| [Client workspaces](llm_agents.md#client-identifiers) | The MCP SDK read an existing four-trial plan through each of three unchanged 0.2.0 profiles. Each server still identified itself as `quant_lab`, exposed only `lab_show` and started zero trials. |

The [registry](../src/qfe_infra/experiments/registry.py) also ran a separate
three-trial comparison with the tagged 0.2.0 source. Both revisions used
seed 81, six symbols, 120 sessions, a two-session embargo and 12 basis
points per round trip. The input checksum and three outcome hashes agreed,
including the expected long-momentum failure. Each revision replayed all
three outcomes. Replaying the old declaration under the new source failed
the source digest check before another attempt could be recorded.
Compatibility with historical imports does not waive replay checks or
make an untrusted archive safe to load.

### Interfaces and local environment

- [Current profiles](../tests/test_lab_profiles.py) generate one `qfe-lab`
  skill and one `qfe_lab` server. The legacy option reproduced the contents
  and file modes of all 18 files from three 0.2.0 clients in both permission
  modes. The SDK checked the Lab, mission and integrated research service
  names and access rules. With networking disabled, `agy mcp list` 1.6.1
  listed each name in a separate disposable global configuration. Neither
  workspace-only configuration appeared in that listing. The
  [authenticated check](#antigravity-cli) used the earlier names. S7 made
  no remote model requests.
- [Native tick scanning](ticks.md) produced the same results and first
  invalid row for both Python loaders against the original library and
  both new library names. A C++ caller built against the old header loaded
  the new compatibility library. Release and sanitizer builds each passed
  both CTest cases with GCC 13.3 and CMake 3.28.3. Other platforms remain
  untested.
- After moving the checkout, both the canonical path and a local compatibility
  symlink reproduced `qfe demo`. Fresh launchers used the physical directory
  and retained the virtual environment interpreter. Archived configurations
  and research outputs were left intact. The [provider tests](../tests/test_tiingo.py)
  and [survey checks](../tests/test_public_surveys.py) used simulated HTTP
  responses only.

### Regression and packaging

- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q`
  passed all **2,830 tests in 665.59 seconds with zero skips** on Python
  3.12.3. This included 17 PostgreSQL 16.16 tests in a disposable
  `quant_test_*` database on a private Unix socket with TCP disabled.
  The cluster stopped after the run. A preliminary run was interrupted
  during compatibility fixes. Only the complete rerun is counted.
- The [core workflow](../.github/workflows/core.yml) passed 515 tests and
  its zero-skip check locally with NumPy 2.5.5 and pandas 3.1.2. It emitted
  131 warnings, including pandas deprecations in statsmodels.
- Python 3.11.18, 3.12.3 and 3.13.15 each passed 195 distribution tests,
  [archive verification](../tools/check_release.py), SHA-256 checks and
  strict Twine checks. In each environment the direct wheel matched the
  wheel rebuilt from the source distribution byte for byte.
- We installed the same Python 3.12 build into three fresh environments
  outside the repository. Each passed `pip check` and the
  [wheel smoke test](../tools/smoke_release.py) with one fill and final
  equity of USD 100,798.70. Both input formats for the
  [16-quarter study](../examples/monetary_policy_to_execution/README.md)
  produced identical reports within each environment. The independent
  verifier counted 107 fills and USD 96,401.46 in final equity. The
  [six-account study](../examples/policy_to_portfolio/README.md) also
  reconciled on Python 3.12. No artifacts were published.

## Antigravity CLI

### Authenticated session and read-only query

**December 21, 2026 (local time).** Antigravity CLI 1.6.1 ran on Linux
x86-64 under WSL with the same source tree as `8360a43`. Each
[`agy acp`](https://antigravity.google/docs/cli/acp/) session used a fresh
synthetic workspace, the client's existing sign-in, `--sandbox` and
`--disable-telemetry`. The checks used ACP version 1.

| Check | Observation |
| --- | --- |
| Workspace configuration only | The client listed `quant-lab` in its available commands. The file monitor saw no process open `.agents/mcp_config.json` during a 9-second check. In a second session with `--process-per-session`, the relay did not start within 10 seconds. Neither session received a prompt. Automatic loading remains unconfirmed. |
| Explicit server in [`session/new`](https://agentclientprotocol.com/protocol/v1/session-setup) | With the workspace MCP file set aside, a local stdio relay observed `tools/list`. The read-only profile listed only `lab_show`. The full profile listed `lab_declare`, `lab_show`, `lab_run` and `lab_replay`. The full profile was used for discovery only. |

The host declared four trials on `synthetic_42` using `REV_5` and `MOM_20`
at one and five trading sessions, a two-session embargo and a round-trip
cost of 10 basis points. Each of two separately authorized prompts requested
one `lab_show` call and asked for the pending trial numbers, completion flag
and attempt count. The relay allowed only the specified tool, request ID
and experiment ID, at most once per session.

| Prompt | ACP-reported total tokens | Result |
| --- | ---: | --- |
| First | 13,398 | The model selected `lab_show`. The verification script cancelled the permission request. No `tools/call` reached the server. |
| Second | 27,462 | The script matched the [permission request](https://agentclientprotocol.com/protocol/v1/tool-calls) to prior updates by session and tool call ID and granted `allow_once`. The server received one `lab_show` call. |

Before the second prompt, an offline SDK check confirmed that the relay
blocked a different tool, a changed request ID, a changed experiment ID and
a duplicate call. In the second native session, the [Lab journal](../src/qfe_infra/lab/service.py)
recorded one `show` event from `agy` with status `ok`, zero attempts and the
same result hash as the original declaration. The model returned
`pending = [1, 2, 3, 4]`, `complete = false` and `attempts = 0`, matching the
plan exactly. Token counts include reported cache reads. Account charges
were not measured.

The prompts explicitly named the tool. Skill selection, trial execution,
recovery, replay and denial of unauthorized access remain untested in the
native client. The first cancellation occurred before Lab authorization.

### Isolated configuration controls

**December 21, 2026 (local time), source revision `8360a43`.** On Linux
x86-64 under WSL, `agy --version` reported 1.6.1. The native checks used
bubblewrap 0.9.0 with networking isolated, disposable home directories and
no user credentials. The [profile generator](../src/qfe_infra/lab/profiles.py)
created a read-only synthetic workspace with `--read-only`.

| Check | Observation |
| --- | --- |
| `agy mcp list` in an empty workspace | No servers listed. |
| Same command with only the generated `.agents/mcp_config.json` | No servers listed. |
| Same command in an empty workspace with a copy of that file at `~/.gemini/config/mcp_config.json` in a temporary home | Listed `quant_lab` as an enabled stdio server with the expected read-only command. |
| `agy acp` in the generated workspace | `initialize` negotiated protocol version 1. `session/new` returned `-32000 Authentication required` before any prompt. |

The [MCP guide](https://antigravity.google/docs/mcp/?tab=cli) distinguishes
global settings from workspace configuration. The listing alone cannot
establish whether a session loads the workspace server. The global copy
was a control for this check. Keep project settings local to the workspace.

The [MCP SDK tests](../tests/test_lab_mcp.py) exercised the generated
Antigravity profile separately. SDK 2.3.0 reproduced all six synthetic
outcomes, including two expected insufficient-history failures, after a
reconnection. It also denied a holdout request. The isolated controls
and SDK tests made no model calls.

## Integrated economic research

**Development checkout after 0.2.0, December 20, 2026 (local time).**
The [fourth cycle](roadmap.md#integrated-economic-research--investment-decision-systems)
covers Phases 34–42, CE18–21 and LLM20–22. Reproduce the code with these
Git tree IDs. They are independent of subsequent commit sign-offs.

| Directory | Tree |
| --- | --- |
| `src/` | `14d29652d7ecc2b93c57b4f274c0074af7e0094b` |
| `tests/` | `7b45fe12c16c307b606b3f9cecedb88281c2fc3d` |
| `examples/` | `13f33f178d43f2982302c9499af23316869c3a30` |

**Environment.** Linux, Python 3.12.3, pytest 9.1.1, NumPy 2.5.3,
pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.10.0, statsmodels 0.14.6,
Julia 1.13.0, JSON.jl 1.12.2, MCP 2.3.0 and llama-cpp-python 0.3.38.
Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for regression.

**Regression.** All **2,792 tests passed in 630.37 seconds with zero
skips**, including 17 PostgreSQL tests. The temporary clusters stopped
after each run.
The [database tests](datasets.md#tests-and-current-limitations) used
disposable PostgreSQL 16.16 clusters listening on private Unix sockets
with TCP disabled. The final run used `.venv/bin/python -m pytest -q`
with dedicated temporary and pytest cache directories.

An earlier pass of 2,785 tests preceded seven additional checks for risk
and report integrity. During documentation work, the next run passed 2,791
tests and failed one. A second Python example on the evidence page broke
the existing script extraction test. The new sensitivity study now runs
as a Bash command. The original reconstruction script, expected scores
and test assertions were unchanged. These test counts overlap.

**Local workflow checks.** The [core selection](../.github/workflows/core.yml)
passed all 490 tests and its zero-skip guard with a separate Python 3.12
environment, NumPy 2.5.5 and pandas 3.1.2. The run emitted 131 warnings
including pandas deprecation notices in statsmodels. The two MCP SDK
modes require local socket-pair writes for the asynchronous event loop.
An earlier restricted run skipped those checks. Both passed with local
socket access. Native client coverage remains [partial](roadmap.md#llm2--outstanding-native-client-verification).

**Packaging.** The five offline release test files in
[distribution verification](../.github/workflows/verify.yml) passed 176
tests on each of Python 3.11.18, 3.12.3 and 3.13.15. A local build from
Git passed `tools/check_release.py`, SHA-256 checks and strict Twine checks.
We installed the same wheel by file path in three separate environments
outside the repository. Each passed `pip check` and
[`tools/smoke_release.py`](../tools/smoke_release.py). Both import names
and the command line reproduced USD 100,798.70 on the demo account.
All three environments reproduced the 16-quarter workflow with 107 fills
and USD 96,401.46. The older [policy example](../examples/policy_to_portfolio/README.md)
also reconciled all six accounts on Python 3.12.
These are local development builds. The published package and tag remain
at [0.2.0](#public-release-020).

| Scope | Evidence | Interpretation |
| --- | --- | --- |
| [Dated inputs](integration.md) | Delayed corrections and parameter changes left earlier information intact. Both filing paths rejected projected accounts. An empty prediction panel preserved existing holdings. | Replay on dates without predictions can differ from the previous version. A cooperating analyst receives only the public prefix. The host must restrict access to private files separately. |
| [Structural models](reference_models.md) | Aiyagari capital cleared within 6.64e−8 goods against 1e−6. The 2022 SCF calibration used 4,595 households. The largest household response derivative error against nonlinear paths was 2.15e−9 against 1e−6. | The survey supplies the shape of income by age. Preferences and monetary transmission remain model assumptions. |
| [GDP forecasts](reference_models.md#gdp-posterior-and-filtered-state) | Sixteen first releases fixed a posterior at 2018-07-28T04:00Z. Restoring the posterior reproduced 25 subsequent forecasts per prior within 4.45e−16 percentage points of the annualized growth rate against 1e−10. | This is a provider-time replay. Local availability at those dates is unknown. |
| [Demand and firm policy](transmission.md) | A Python forward calculation and Julia backward induction agreed to 1.4e−15 currency units against 1e−10. The maximum gain from a unilateral deviation was zero across 32 subgames. | The conditional pricing examples assume a specified kernel, tax treatment and financing rule. |
| [Control and execution](integrated_investment.md) | The finite study compared seven policies on 64 paths. An exhaustive two-step comparison covered 7,776 assignments. Separate two-venue checks reconciled fees and fills through partial execution. | The control benchmark uses a known finite law. The execution benchmark uses simulated books. |
| [Standalone study](research_evidence.md#monetary-policy-and-market-execution) | On all three Python versions the generator was removed before replay. Equivalent JSON and CSV archives produced identical reports within each environment. Stock and dynamic accounts reconstructed to the cent at USD 144,521.62 and USD 139,658.58. | The 36 quarters, three homebuilders, market and alternative subscription provider are synthetic. The two formats describe the same history. |
| [Independent review](integrated_agents.md) | The script passed all six cases per arm. Both local models recorded zero approvals in every model-driven arm. On the separate flagship decision, the script bought 355 shares with USD 7.10 in fees. The two models received no approval and left the main report unchanged. | The single-security exercise used its own paper account and explicit grants. The directed arm used fixed instructions. No live orders or remote model calls were involved. |

The [standalone verifier](../examples/monetary_policy_to_execution/verify.py)
uses only the Python standard library. It independently recalculates
first-disclosure errors, equally weighted return moments, scores, hedge
budgets, expiry wealth and the account ledger. The first implementation
used different divisors for variance and covariance. Using the same
scenario probabilities left all eleven comparison summaries unchanged.
The [flagship checks](../tests/test_flagship.py) cover altered evidence,
missing filings, provider replacement and rejected grants. Synthetic
performance and the two historical input checks provide no evidence of
historical trading profitability.

## Issuer research

**Development checkout after 0.2.0, December 20, 2026 (local time).**
The [third research cycle](corporate_finance.md) runs from Phase 29 to
LLM19. The Python and Julia sources are identified by Git subtree
`085a9f28307030036be558cca7e850758cf5a0a8` at `src/`. These changes have
no new distribution version. The original [0.2.0 checks](#version-020)
apply to the earlier release.

**Regression.** All **2,626 tests passed in 443.11 seconds with zero skips**.
The `tests/` subtree was `bc17da4cd1b6d542dda20a52e0ef5f341d63a599`.
The run included 17 PostgreSQL integration tests in a temporary 16.16
cluster using a disposable test database, a private Unix socket and no
TCP listener. The cluster stopped after the run. The earlier 2,618-test
pass preceded eight additional checks for invalid inputs, altered evidence
and recovery. The counts overlap.

The expanded [core workflow](../.github/workflows/core.yml) passed all
381 selected tests and its zero-skip guard locally. An initial run crossed
a Git commit between paired QAH experiments, changing their revision-bound
identifiers. Running at one fixed revision resolved the mismatch. No
assertion was relaxed. Julia studies, optional library comparisons and
local model inference remain separate from that CI selection.

**Environment.** Linux, Python 3.12.3, NumPy 2.5.3, pandas 3.0.6,
SciPy 1.18.1, statsmodels 0.14.6, linearmodels 7.1, scikit-learn 1.10.0,
Julia 1.13.0 and JSON 1.12.2. The agent runs used Pydantic 2.14.4,
SQLite 3.45.1 and llama-cpp-python 0.3.38. No provider requests, remote
model calls, sealed research evaluations or trading permissions were needed.

| Scope | Local result | Boundary |
| --- | --- | --- |
| [Accounting and ratios](issuer_accounts.md) | Both whole-dollar journals matched. On five archived issuers in FY2020–24, 80 balance sheets, 95 cash changes and 39 full cash roll-forwards reconciled. Of 300 annual comparisons, 190 matched and 110 lacked inputs. | The New York filing-day convention approximates public availability. Retained earnings adjustments were missing. Only 19 quarters supported the simplified industrial ROIC. |
| [Forecasts](issuer_forecast.md#reference-runs) | At the start of 2026 UTC, 25 one-quarter and seven four-quarter first releases supported common direct forecasts. A separate synthetic market supplied 37 and 31 comparisons including linked projections. | Historical product assumptions were unavailable. The sample cannot establish forecast superiority. |
| [Valuation and policy](corporate_valuation.md) | The annual case gave USD 1,500 by FCFF and APV and USD 1,020 by FCFE and dividends. Seven financing cases reconciled to within USD 2.1e−14 in an independent decimal ledger. | Synthetic annual flows, stated leverage, tax and reinvestment assumptions. |
| [Product markets](product_market.md) | Identified price sensitivity 1.25. The weak and invalid designs yielded no structural estimate. Pass-through error was below 1.3e−10. | Exclusion is known by construction. |
| [Dynamic finance](dynamic_firm.md) | The 640-interval reference changed initial value by 0.001671 relative to 320 intervals. The CE9 value error was below 0.00012 at 5,120 intervals. | The cash and debt grids remained fixed. |
| [Production pricing](production_pricing.md) | Planner investment differed by less than 1.7e−7. Replication and clearing errors were below 1e−12. The deterministic DCF discrepancy was below 3e−16. | Synthetic complete markets, with the constant rate check limited to the flat consumption case. |
| [Issuer research](issuer_mission.md#local-results) | In each of two runs the script passed 6/6, and GGUF hashes `2e8040ce` and `2fa3f013` each passed 0/6. Each model consumed 1,959 tokens per run. | Six related structured tasks. Independent review blocked every unsupported model report. |

**Optional comparisons.** In an isolated Python import directory,
numpy-financial 1.0.0 (BSD-3-Clause) matched the example NPV exactly.
PyBLP 1.3.0 (MIT) matched demand, costs and normalized product profits
within 4.8e−14. Run `python examples/corporate_valuation.py --check-npv`
and `python examples/product_market.py --with-pyblp` with those packages
available. These comparisons use synthetic data. The Python and Julia
dependency manifests are unchanged.

**Additional discounting check.** The installed wheel ran 432 combinations
of payment counts (1, 2, 7), equity costs (8%, 10%, 12%), debt costs
(3%, 4%), tax rates (0%, 25%), debt weights (0%, 25%, 50%) and terminal
policies (liquidation or growth at 0%, 1.5%, 2.5%). Annual FCFF in year
t was 70 + 5t. With zero cash at time zero and continuing values added to
the last payment, the largest absolute differences from numpy-financial
were below USD 4.6e−13 for operations and USD 2.1e−12 for equity. The
APV discrepancy against the same firm value was below USD 9.6e−12.

**Installation.** The [local builder](publishing.md#check-a-local-build)
checked a direct wheel against the source distribution rebuild. The
checksums and strict Twine checks passed. In separate base installations
on Python 3.11.18, 3.12.3 and 3.13.15 the CLI and API smoke checks passed,
the two import names shared the same Account type and the three
synthetic accounts, valuation and financial policy summaries were
byte-identical across versions. With additional dependencies on Python
3.12 the installed wheel also ran CE15–CE17 and scripted issuer research.
The two forecast studies reproduced the checkout's reports, including
training labels and exclusions. The historical statement digest starts
with `ef927634c6cf9d77` and the synthetic one with `409f0eb1a99d1fdc`.
The builds were local only.

## Version 0.2.0

On December 19, 2026 the full Linux regression on Python 3.12.3 passed
**2,466 tests in 516.26 seconds with zero skips**, including 17 PostgreSQL
integration tests. The temporary PostgreSQL 16.16 cluster used a private
Unix socket and a disposable test database with TCP disabled. It stopped
after the run. The tested Git tree was `3ef7e177e8bf1845422ec23f9efd91ac6295de48`.
The subsequent focused run passed 183 tests, including a new package
description check. The two counts overlap.

**Distribution checks.** Clean clones ran the release steps on Python
3.11.18, 3.12.3 and 3.13.15 using cached dependencies. The direct wheel
and the wheel built from the verified source archive matched within each
build. Checksums, strict Twine checks, dependency checks and installed
API and CLI replays passed. The installed strategy tutorial ended at
USD 10,027.40. On Python 3.12.3, a separate pip installation from the
source archive matched all 273 package files in the wheel.

**Package description.** After the full regression, a dedicated
[PyPI description](pypi.md) and link test replaced the use of the repository
README in package metadata. With readme_renderer 46.0 and comrak 0.0.16 the
rendered page had seven HTTPS links and no relative file paths. Comparing
wheels built with the same toolchain before and after this change showed
that only METADATA and RECORD differed. Citation metadata passed the CFF
1.2.0 schema. Both distributions contained the reviewed license and notice.

**Offline examples.** The standalone policy experiment passed its independent
six-ledger audit outside the checkout. Separately, the README risk study
used the installed wheel and the source archive's examples. It recorded
2,123 fills over 118 sessions across six accounts. Recomputing each
account's final equity from the 30 security-level net profit and loss
figures gave a maximum discrepancy below USD 0.000001. Cumulative returns,
drawdowns and annualized volatility matched to within `1e-10`. Both studies
used synthetic inputs.

These checks concern local builds. Use the [production workflow](publishing.md#production-releases)
for the reviewed merge commit and the corresponding GitHub and PyPI files.

### Public release 0.2.0

[PR #3](https://github.com/Weittgenstein/qfe-infra/pull/3) passed the DCO,
core and three distribution jobs. On the merged commit
[`4999b15`](https://github.com/Weittgenstein/qfe-infra/commit/4999b154760b97e96e3c66dbf99a4fab51b4020f),
[core regression](https://github.com/Weittgenstein/qfe-infra/actions/runs/50469725864)
passed 245 tests. [Distribution verification](https://github.com/Weittgenstein/qfe-infra/actions/runs/50469725850)
passed 166 tests on each of Python 3.11, 3.12 and 3.13.

The [preparation run](https://github.com/Weittgenstein/qfe-infra/actions/runs/50469896840)
produced the five assets attached to [v0.2.0](https://github.com/Weittgenstein/qfe-infra/releases/tag/v0.2.0).
The downloaded source distribution matched all 694 tracked files. All
273 installed package files in the prepared wheel matched the local build.
The [production run](https://github.com/Weittgenstein/qfe-infra/actions/runs/50470123874)
uploaded the original distributions via OIDC. The upload job succeeded,
but the run failed when its readback exhausted 12 attempts. At that time,
a local request to the PyPI version endpoint also returned HTTP 404.
Once the version became visible, a [verification-only run](https://github.com/Weittgenstein/qfe-infra/actions/runs/50470614640)
passed on Python 3.12.16 without repeating the upload. Both downloads from
[PyPI](https://pypi.org/project/qfe-infra/0.2.0/) matched the GitHub files.
Pip resolved the same wheel without a version constraint. A fresh environment
reproduced the one-fill demo with USD 1.30 commission and USD 100,798.70
final equity.

| File | SHA-256 |
| --- | --- |
| `SHA256SUMS` | `781b43b05c4ae72a861ade2230f907ad60c82059ed8e5f81056b2994bc24f920` |
| `qfe_infra-0.2.0-py3-none-any.whl` | `5c0d641f5e865071e735cb05d7e749bf9ad607445a3e04d0ae75c21b6ecb34b4` |
| `qfe_infra-0.2.0.tar.gz` | `90eaa13d8c377bb8193c64287f9b6ccd2d0b4dd623d5ea1fda07d2f30ba7eae7` |

## Production workflow

On December 19, 2026 the [production workflow](publishing.md#production-releases)
was checked with the package still at `0.2.0rc1`. GitHub reported one
deployment rule for the `pypi` environment, a branch named `main`. The
required reviewer was `Weittgenstein`. Self-review was allowed for the
single maintainer and administrator bypass was disabled. The separate
`testpypi` environment retained its original settings.

Three clean Linux clones of Git tree `63102a055057153b77c9bf27e7751374b46a0290`
ran the distribution checks using cached dependencies. On Python 3.11.18,
3.12.3 and 3.13.15, all 165 targeted tests passed per interpreter. The
direct and source builds produced identical wheels within each run.
Checksums, strict Twine checks, dependency checks and clean API and CLI
installs passed. The 3.12 run also verified all six example ledgers.
Actionlint 1.7.12 accepted all four workflows.

The builder rejected the candidate when asked for a final version. A
disposable local repository used a synthetic version (`9.8.7`) to exercise
the final build, manifest handoff and readback on Python 3.12.3. Simulated
GitHub and PyPI responses exercised the checks around approval. Only the
two original distribution files reached the upload directory. Pip resolved
the wheel offline from those files and the installed demo matched the
ledger. Negative cases included changed refs or assets, an upload rerun,
an existing version and an unavailable index.

No production workflow ran on GitHub. The tests did not exercise real
approval, OIDC exchange or PyPI publication. No tag or GitHub Release was
created. The full regression remains a separate release check.

## Community and external use

On December 19, 2026 the development branch retained version `0.2.0rc1`.
The [original TestPyPI files](#testpypi-candidate) predate the new example,
community documents and workflows. Record the Git revision together with
the package version. No new release was uploaded.

**Governance.** GitHub reported one writer and an unprotected `main` at
`179318c`. After activation, the [ruleset](https://github.com/Weittgenstein/qfe-infra/rules/29971360)
matched the [reviewed configuration](../.github/main-rules.json) on the
effective branch rules API. GitHub reported `protected=true` on `main`
and zero applicable rules on the working branch. The five required checks
use the GitHub Actions app. No bypass actor was configured. This check
read the settings without attempting a direct push. [PR #1](https://github.com/Weittgenstein/qfe-infra/pull/1)
passed [DCO and the three distribution jobs](https://github.com/Weittgenstein/qfe-infra/actions/runs/50464124152)
and [core regression](https://github.com/Weittgenstein/qfe-infra/actions/runs/50464124170).
Both [distribution](https://github.com/Weittgenstein/qfe-infra/actions/runs/50464699332)
and [core](https://github.com/Weittgenstein/qfe-infra/actions/runs/50464699327)
workflows passed on the merge commit `5423681`.

**Core CI.** In a separate shallow clone on Linux, all shell steps of the
[core job](../.github/workflows/core.yml) passed with Python 3.12.3 and
local dependency wheels. All 245 tests passed without skips. Statsmodels
0.14.6 emitted ten pandas deprecation warnings. The skip guard also
rejected a simulated missing dependency. Actionlint 1.7.12 accepted the
three workflow files.

**Regression and packaging.** The full local suite passed 2,405 tests in
529.51 seconds on Python 3.12.3, with zero skips. That includes 17 tests on
a new disposable PostgreSQL 16.16 cluster with a private Unix socket and
TCP disabled. The cluster stopped after the run. Documentation and the
Markdown view of the independent audit were completed during the run.
The final focused run covered 120 documentation, example, workflow,
distribution and sign-off tests. All passed. Counts overlap.

Separate local clones ran the distribution workflow's release steps on
Python 3.11.18, 3.12.3 and 3.13.15. On each interpreter all 104 targeted
tests passed, the direct and source builds produced matching wheels,
both distributions passed strict Twine checks, and the clean installation
replayed the demo. The 3.12 job also installed the example dependencies,
rechecked the wheel identity and verified all six ledgers outside the
checkout. These runs used cached dependencies and did not dispatch Actions.

**External research.** A clean Python 3.12.3 environment installed the
TestPyPI wheel by its verified file path with the `econometrics` extra.
From outside the checkout, Julia 1.13.0 and the bundled Julia project ran
`qfe_infra.joint.policy.policy_study` twice. One calibration used synthetic
growth. The other used 29 first GDP releases from the local archive.
Both markets were simulated. Independent reconstruction of all four rows
and three scores in the [pricing and welfare comparison](research_evidence.md#pricing-and-investor-welfare)
matched the displayed precision. Maximum absolute score difference from
the API was below 1.43 × 10⁻¹⁴.

A separate one-period CRRA allocation used equal probabilities, risky
gross returns 1.25 and 0.85, safe return 1.01, risk aversion 3 and initial
cash 100. At 0, 1, 50 and 500 bp the optimal purchases were approximately
34.541, 34.449, 29.995 and 0. The interior solution equates marginal
utilities weighted by excess payoffs after purchase cost. Clipping that
solution to feasible purchases matched the solver within 2.46 × 10⁻⁶.

**Agent access.** A separate clean installation of that wheel with `mcp`
and SDK 2.3.0 exercised the [documented paths](llm_agents.md#在自己的项目中试用).
All three read-only profiles exposed only `show` through the workspace CLI
and `lab_show` through MCP. The Python mission ran to completion. The CLI
mission paused after two steps and resumed in another process. Each recorded four
successes, two expected insufficient-history failures and six matching
replays. A separate read-only server exposed `qah_status` for one task.
The local stdio check needed permission to create sockets. No native
client inference, remote model or paid API call was involved.

**Policy example.** A fresh Python 3.12.3 environment installed a local
development wheel and the [example dependencies](../examples/policy_to_portfolio/requirements.txt)
from cached files. NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and
SciPy 1.18.1 ran the copied project under `python -I`. The reference
and Julia 1.13.0 paths passed the standard-library ledger audit under
`python -I -S`. All nine consumption and price pairs agreed within 1e−10.
The three survey accounts' final NAV differences were below USD 1.1e−9.
The [cost and seed comparisons](research_evidence.md#policy-news-and-trading-costs)
used the local development environment with NumPy 2.5.3 and pandas 3.0.6.
The study script SHA-256 starts with `44fdf3c5f4e3`.

An early prototype drew surveys and announcements from a single stream.
Extending the horizon moved the announcement draws and changed earlier
outcomes. With seed 123 the prototype reset survey account ended at
USD 99,051.93 at 2 bp. Separate streams now preserve the prefix and give a
different sample at the same seed. The change in NAV is not an improvement
on a fixed sample. Tests also delay a label past the fit time, change a
future announcement, omit a session and corrupt prices, targets and balances.

## TestPyPI candidate

On December 18, 2026 the [push checks](https://github.com/Weittgenstein/qfe-infra/actions/runs/50260776605)
passed on Python 3.11–3.13 at `daaabf6` on `main`. The [manual run](https://github.com/Weittgenstein/qfe-infra/actions/runs/50260948208)
then built [qfe-infra 0.2.0rc1](https://test.pypi.org/project/qfe-infra/0.2.0rc1/)
with Python 3.12.16 and setuptools 84.2.1. All 74 targeted tests and both
strict Twine checks passed. The `testpypi` job environment used GitHub OIDC
to publish the two checked files to TestPyPI.

| File | SHA-256 from the original build record |
| --- | --- |
| `qfe_infra-0.2.0rc1-py3-none-any.whl` | `d71fec7ff3f7faa3b0c636a2515d4cfee6f3e931bdc216d86303ac8cbf5503d4` |
| `qfe_infra-0.2.0rc1.tar.gz` | `e7481409c836cfdfe0f7cb3445335630bb30efb1f96d53f11e5891104165bcc9` |

Both TestPyPI metadata digests and both downloads matched the build record.
The wheel resolved separately by pip from the TestPyPI simple index matched
the direct download byte for byte and passed a clean install on Python 3.12.16.

An independent local download matched both original GitHub artifacts byte
for byte. Fresh environments on Python 3.11.18, 3.12.3 and 3.13.15 installed
that wheel with locally cached dependencies. In all four environments,
`pip check` passed and the [installed API and CLI checks](../tools/smoke_release.py)
reproduced one DEMO fill and USD 100,798.70 final equity with both module names.
This rehearsal covered distribution and installation only. It created no
Git tag, GitHub Release or production PyPI release.

## TestPyPI preflight

The first hosted [distribution verification](https://github.com/Weittgenstein/qfe-infra/actions/runs/50256606558)
at `3f79352` passed the three Python jobs. The PR-only sign-off job was
skipped on that push. It did not upload packages.

On December 18, 2026 the separate [candidate workflow](publishing.md#testpypi-rehearsal)
passed actionlint 1.7.12. All 88 local release, workflow, sign-off and
readback tests passed. Synthetic index responses exercised propagation
delays, wrong versions, missing or withdrawn files, redirects and mismatched
hashes. Both candidate distributions passed Twine 7.0.0 strict checks.
The [subsequent upload](#testpypi-candidate) used the hosted build record.

## Distribution workflow

On December 18, 2026 the [new installation paths](../README.md) in
`56dfb6c` were checked against the public `main` snapshot at `481dc40`.
Installing the GitHub ZIP from outside the checkout reproduced the single
DEMO fill at USD 103 and final equity of USD 100,798.70 through both
the CLI and Python API. A separate clone with the research, ML and risk
extras reproduced all six synthetic accounts with 118 observations each.
Security-level P&Ls reconciled to equity changes within USD 7e−11.

The contributor check initially failed two import tests with only the
`test` extra. The machine learning alias imports scikit-learn. Installing
`.[ml,test]` in a new environment fixed both failures. At `0cb4cb9` all
66 tests listed in the README passed in a fresh editable installation.

**Release verification at `0cb4cb9`.** Each row used a separate shallow
clone on Linux and ran the shell steps from the [workflow](../.github/workflows/verify.yml)
using local dependency wheels. Each run installed the resulting wheel in
a second environment outside the checkout. The 56 tests include packaging,
workflow configuration and DCO checks. The runs cover overlapping cases.

| Python | setuptools | NumPy / pandas | Targeted tests | Clean install and replay |
| --- | --- | --- | --- | --- |
| 3.11.18 | 79.0.1 | 2.4.6 / 3.1.2 | 56 passed | Passed |
| 3.12.3 | 84.2.1 | 2.5.5 / 3.1.2 | 56 passed | Passed |
| 3.13.15 | 84.2.1 | 2.5.5 / 3.1.2 | 56 passed | Passed |

Each source archive had 673 tracked files and eight generated entries.
Each wheel had 280 files. Direct and source archive builds matched byte
for byte within each toolchain. Across these builds only WHEEL and RECORD
contents differed. All four checksums, both Twine 7.0.0 strict checks and
`pip check` passed in each row. The API, console command and both module
names returned the same DEMO metrics. The unpacked 3.12 source distribution
also passed all 56 tests.

The builder rejected an expected final version of `0.2.0` for the candidate
and refused to overwrite an existing output directory. The workflow passed
actionlint 1.7.12. A local PR simulation checked the contributor tip using
the target's script, accepting the signed-off history and rejecting a
missing sign-off. No hosted workflow, package upload or tag creation took
place. These targeted checks cover distribution changes. The last full
engine regression is recorded [below](#open-source-candidate).

## Open-source candidate

The December 18, 2026 checks cover the local `0.2.0rc1` candidate, including
the [literature](literature.md) and [price reconciliation](tiingo.md#august-2020-aapl-reconciliation)
changes in `49851af`. The Python implementation digest starts with
`9103fe38dbb5`. Use the original environment to [replay older studies](publishing.md#replaying-earlier-results).

**License and contributions.** The [Apache-2.0 text](../LICENSE) matched
the system copy byte for byte. [CITATION.cff](../CITATION.cff) passed
validation against the official [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/1.2.0/schema.json). The [DCO tests](../tests/test_dco.py)
used local Git repositories with signed-off and unsigned commits, merges,
shallow history and diverged branches. They check the author trailer.
The check cannot establish the signer's identity or rights.

**Distribution.** The [build checks](publishing.md#check-a-local-build)
with Python 3.12.3 and setuptools 78.1.0 covered 669 tracked files and
eight generated source archive entries. The wheel contained 273 package
files and seven metadata files including both license files. The direct
and source archive builds produced identical wheels. The installed metadata
identified `Apache-2.0`, and both installed license files matched the sources.

- Fresh offline wheel installs on Linux with Python 3.12.3 and 3.13.15
  passed `pip check`. On 3.13 the console command and both module names
  reproduced six identical CSVs with the compiler off the search path.
  The demo reached USD 100,798.70. Building the C++20 source from the
  archive with GCC 13.3.0 passed both CTests. Python and native batch
  results matched for both accounts.
- A separate installation from the source archive with research, ML and risk
  extras passed `pip check` and the [external strategy](extensions.md) reached
  USD 10,027.40. The [synthetic study](../README.md#six-account-study) had 118
  observations in each of six accounts. The maximum absolute difference
  between the sum of 30 security P&Ls and the change in equity was below
  USD 7e−11.
- The v2 literature study was repeated twice with local GGUF files.
  The rules passed both layouts. SmolLM2-135M and 360M answered 6/10
  and 3/10 choices correctly respectively. Neither produced a valid
  proposal. Only the rules registered the single declaration. No trials
  ran and the holdout stayed sealed.

**Regression.** The full Python 3.12.3 suite passed **2,327 tests in
464.12 seconds with zero skips**. This includes 17 PostgreSQL checks on
a disposable `quant_test_*` database using PostgreSQL 16.16 with only
a private Unix socket. The server stopped after the run. The 113 focused
tests overlap with the full suite.

The evaluation used synthetic prices for the new AAPL ledger tests. It
did not verify vendor quotes or a user's subscription. Public distribution,
repository settings and [native LLM client coverage](llm_agents.md#外部客户端)
are outside these checks.

## Native bar replay

The [N1–N7 implementation](native_replay.md) keeps Python callback replay
as the default. [Batch comparisons](native_replay.md#n7) use signed share
instructions. These tests cover execution and accounting, with no live venue
or investment performance claim.

**Historical compatibility.** Run each wheel in a separate interpreter with
the same dependencies. Recheck results with the [independent account
audit](../src/qfe_infra/comparison/audit.py). The S6 wheel at `1fe9f75`
and the replacements at `ac3b0de` and `7de56a2` gave identical digests over the nine N1
result tables on the following local [2015–24 snapshots](history_pilot.md#daily).
Use sorted symbols, USD 100,000 and 50 bps slippage. The periodic target
schedule is defined by the [N1 benchmark](../examples/benchmark_bars.py).
The moving average uses 5 and 15 observations, 10 warmup sessions and
seven shares per entry.

| Snapshot | Strategy | Trading sessions | Orders / fills | Ledger SHA-256 prefix |
| --- | --- | ---: | --- | --- |
| XNAS, 12 stocks | Periodic targets | 2,516 | 4,076 / 4,076 | `e5fc66932bcfa379` |
| XNAS, 12 stocks | Moving average | 2,506 | 2,275 / 2,275 | `6b9b3a76a41999e0` |
| XNYS, 7 stocks | Periodic targets | 2,516 | 2,748 / 2,748 | `120b79cbc76f1f15` |
| XNYS, 7 stocks | Moving average | 2,506 | 1,371 / 1,371 | `d4ec6fd77412f65e` |

The two universes are selected historical samples. The XNYS replay excludes
T because an adjustment represents a separate security distribution.
The [union calendar correction](native_replay.md#n3) is covered separately.
Do not overwrite archived identities. Use the [original implementation](publishing.md#replaying-earlier-results)
for historical registries or in-progress missions.

**Native and package checks.** Release and Debug CTest each passed the tick
and cash replay checks on Linux. Debug enabled address and undefined behavior
sanitizers with leak checking. Both `ac3b0de` and `7de56a2` source archives
reproduced their direct wheels byte for byte using Python 3.12.3 and setuptools 78.1.0. A clean
offline wheel installation with base dependencies passed `pip check` and
`qfe demo`. The two-account example returned USD 100,798.70 and USD 100,398.70
with Python and with a Release library built from each unpacked source archive. The implementation
digest at `7de56a2` starts with `cb04d604318f`. No previous registry or task
record was migrated.

The `7de56a2` wheel also passed a fresh offline install and `pip check` under
Python 3.13.15 with NumPy 2.5.5 and pandas 3.0.5. With no compiler on the
executable search path, the Python API and both installed module names
worked. `qfe demo`, `python -m qfe_infra demo` and the legacy
`python -m quant_engine` with explicit DEMO directory and symbol produced
identical CSVs for all six tables. Both batch accounts reached the same
two balances with Python and the prebuilt native library. These are smoke
checks on Linux. The full regression used Python 3.12.3.

**Regression.** At `ac3b0de`, 2,297 tests passed in 421.12 seconds with
zero skips. Repeated loading then exposed ten mapped copies of the same
library in ten constructions. At `7de56a2`, one mapping remained. A
[concurrent loading test](../tests/test_replay_abi.py) checks reuse and
replacement at the same filename.

The final `7de56a2` regression passed **2,298 tests in 425.41 seconds
with zero skips**. Both full runs included 17 PostgreSQL integration checks,
each run on its own disposable `quant_test_*` database with PostgreSQL
16.16 and a private Unix socket. The database servers were stopped after
the runs. The targeted checks overlap with these totals. Native LLM client
coverage is unchanged.

## Consolidation

### S6 source and distribution checks

**Scope.** The December 18, 2026 audit covered the 225 commits reachable
at `167c0ea`, the local tag, 643 historical paths and 1,613 distinct file
objects. The current tree at that revision had 642 tracked files. Git history
at that revision included the [book migration](migration.md) and no companion
archive or project license. The [current inventory](publishing.md#scope-and-provenance)
reflects the later replacement and licensing work.

All scanned file objects were UTF-8 text. Path and content checks included
provider configuration, password-bearing URLs, key and token patterns,
archives, private datasets and model files. Candidate review found no
confirmed credentials. Six documentation paths contained personal home
directory paths in 44 older file objects. Those paths were absent at the
tip and in the inspected distributions. Publishing existing Git history
would expose them. The review excluded unreachable objects, remote-only
history and ignored local files. Pattern checks can miss secrets.

**Packages.** Before S6 the source distribution omitted the shared pytest
fixture, examples, documentation and native source. At `1861985` the
[build check](publishing.md#check-a-local-build) verified 646 tracked files
and eight generated files in the source distribution. The wheel had 270
package files and six metadata files including the [notice](../NOTICE.md).
All 270 package files matched the committed sources. The installed metadata
matched all 11 optional dependency groups and 40 requirement entries in
`pyproject.toml` including the two base requirements. The Python implementation
digest remained `94fe7fdc2fed…` from S5.

| Linux / WSL build | Base installation | Wheel SHA-256 prefix |
| --- | --- | --- |
| CPython 3.12.3, setuptools 78.1.0 | NumPy 2.5.3, pandas 3.0.6 | `0c2dd884ce3c` |
| CPython 3.13.15, setuptools 84.2.1 | NumPy 2.5.5, pandas 3.0.5 | `a79cf61d44b0` |

Direct and source-distribution wheels matched byte for byte within each
toolchain. Across toolchains only the contents of WHEEL and RECORD differed.
An isolated pip wheel build from the 3.12 source archive with the same
timestamp matched the first wheel. Archive hashes identify individual builds.

**Fresh installations.** Local cached dependencies supplied four separate
environments. Editable and wheel installs on 3.12, a wheel install on 3.13
and a 3.12 install from the source archive with research, ML, risk,
econometrics, database and test extras passed `pip check`. Outside the
checkout, both module names and the console command reproduced DEMO equity
of USD 100,798.70. All six CSV files matched. The [external strategy](extensions.md)
finished at USD 10,027.40. In the unpacked source tree, 100 targeted tests
passed with zero skips using the new scientific environment.

- The [six-account example](../README.md#six-account-study) ran on synthetic
  inputs with 118 observations per account. The sum of the 30 security-level
  P&L entries for each account matched its equity change within USD 6.37e−11.
- The [Julia demand check](economics.md#ce1) used a fresh depot populated
  from cached package sources, Julia 1.13.0, JSON 1.12.2 and linearmodels 7.1.
  With 2,016 synthetic observations the slope differed by 6.27e−14 or less
  between Python and Julia. CMake 3.28.3 and GCC 13.3.0 built the unpacked
  C++20 source and the standalone CTest passed.

**Full regression.** The checkout's Python 3.12.3 development environment
passed **2,219 tests** in 454.09 s with zero skips. This includes 15 new
distribution checks and 17 integration tests on a dedicated disposable
PostgreSQL 16.16 instance listening only on a temporary Unix socket. The
targeted runs above overlap with the full suite.

These local checks exclude Python 3.11, other operating systems, fresh
network downloads and native LLM client validation. No release was tagged
or published.

### S5 engineering reliability and compatibility

On December 18, 2026 we compared `1fee259` with the S5 implementation
through `4ff618f`. Local wheels used Python 3.12.3 with the same development
dependencies, including NumPy 2.5.3, pandas 3.0.6 and PyArrow 26.0.1.
The full suite passed **2,204 tests** with no skips in 459.11 s, including
17 on an isolated, disposable PostgreSQL 16.16 instance. The tested Python
source digest starts with `94fe7fdc2fed`. We ran the separate ledger example
in `537eeb9` against both wheels. No provider requests or live orders were made.

**Opening position limits.** Three of the five new [synthetic cases](../tests/test_target_execution.py)
failed before `f527f01`. Earlier buys could let an overweight purchase through.
A partial sale could cause an eligible buy to fail. The corrected account
passed all five, including the zero-slippage boundary.

The [Decimal check](backtesting.md#opening-position-limits) passed on 120
synthetic sessions and a local three-stock snapshot of AAPL, AMZN and MSFT
from 2022-01-03 through 2024-12-31. It covered 753 historical sessions,
including dividends and a split. The format 2 manifest SHA-256 starts with
`8ca2cca83833`. Both runs began with USD 100,000 and charged USD 0.013 per
share with a USD 1.30 minimum.

| Slippage | Buy checks | After a fill at that open | Fills | Weight rejections | Split cancellations | Largest daily cash or NAV error (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 bp | 221 | 220 | 422 | 8 | 0 | 5.83e−11 or less |
| 50 bp | 213 | 211 | 416 | 9 | 1 | 4.52e−10 or less |

Every S5 buy decision and daily share count matched. At 50 bp the same check
on `1fee259` found two incorrect rejections, AMZN on 2023-01-03 and AAPL on
2023-05-19. That path had 410 fills. At zero slippage both versions passed.
These are simulated orders on selected stocks. The check takes submitted
quantities as given and makes no claim about performance or execution quality.

**Installed interfaces and earlier results.** Outside the checkout, all 243
implementation submodules shared object identity across the two import names.
Eight pairs of CLI help screens matched after normalizing names. The DEMO
metrics and six CSV files matched the previous wheel. Both import names ran
the [external strategy](extensions.md) to USD 10,027.40. Invalid configuration
and missing files returned code 2 in both daily module CLIs.

- The [replay check](publishing.md#replaying-earlier-results) used synthetic
  seed 7, MOM_20, REV_5 and MOM_252_21 at horizons 1 and 5. S5 read the
  earlier declaration and 12 attempts, then rejected a replay under changed
  source without adding an attempt. The original wheel reproduced all six
  trials, including two expected failures. A fresh declaration under S5
  matched the input digest and all six outcome hashes.
- A trusted synthetic Ridge archive created with the original wheel passed
  [forecast verification](../src/qfe_infra/ml/archive.py) under S5.
  All 30 predictions across three folds matched with scikit-learn 1.10.0
  and Joblib 1.6.0.
- The [mission checks](llm_agents.md#llm5) covered permissions, failed
  inference costs and recovery. A paused legacy mission survived a denied
  source change and completed in its original environment. A separate
  external Python adapter started a research task under `quant_engine`.
  An altered configuration could not advance it. The original configuration
  resumed it in a fresh process under `qfe_infra` and completed the replay
  with the holdout sealed.
- In a new mission, replacing the GGUF after the first step was denied and
  the status was unchanged. Reattaching the original model (SHA-256
  prefix `2e8040ceae78`, llama-cpp-python 0.3.38) completed the synthetic
  replay in seven decisions, six tool calls, twelve attempts and 1,872
  reported tokens. This local run leaves native client verification open.

### S4 model index and evidence checks

On 2026-12-18 the [model index](models.md) covered 67 entries across five
guides. The production code was unchanged from `795ab8e`. A targeted run
covering 93 test files, including every test file referenced by those guides,
passed **1,175 tests** with zero skips in 279.15 s. After adding the index
and report checks, **18 tests** passed with zero skips in
`tests/test_documentation.py` and `tests/test_joint_policy.py`. These runs
overlap. No full suite or PostgreSQL run was performed for S4.

The offline runs used Python 3.12.3, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1,
statsmodels 0.14.6, Julia 1.13.0 and JSON.jl 1.12.2. We reused the
[French ZIPs](empirical_pricing.md#离线复现) from vintage 202610 and the
[GDP archive](empirical_validation.md#验证记录) with 350 vintage records and
SHA-256 prefix `e9ba4403a270`. We made no provider requests and performed
no new native client evaluations.

- **Synthetic checks.** The [European benchmark](derivatives.md#reproduce-the-benchmark)
  passed its acceptance checks. A separate normal CDF calculation matched
  the analytic call at USD 10.45058357 to within USD 1e−12. The
  [variance strip](joint.md#方差) differed from 0.22² by 6.235e−6.
- **Two calibrations, simulated outcomes.** For [Phase 18C](research_evidence.md#pricing-and-investor-welfare)
  the published script rebuilt four sets of pricing errors, gross return
  errors and consumption equivalents to within 1e−10 from the CSVs.
  The automated check also rejected a missing held-out realization.
- **Historical inputs.** We reconstructed [industry pricing errors](research_evidence.md#size-and-value-on-held-out-industries)
  from 29,645 scored asset-months and [GDP forecast losses and hypothetical utility](research_evidence.md#gdp-first-releases-and-a-hypothetical-decision)
  from 25 first releases. The reported differences matched within 1e−12 in
  their original units. Resampling the exported paths independently with
  2,000 circular block draws reproduced both endpoints of all five paired
  intervals within 1e−12. The seeds were 1806 for the two simulated return
  comparisons, 2401 for industry pricing and 1402 for the two GDP comparisons.

Other indexed findings retain the scope and dates of their original studies.

### S3 installation and examples

On December 17–18 we tested the [installation guide](getting_started.md) from a clean
source copy with Python 3.12 and cached wheels. Two fresh virtual environments
used only base dependencies. Both the editable install and a separate wheel
installation reproduced the DEMO ledger. The [external strategy](extensions.md)
bought at 103, sold at 106 and finished at USD 10,027.40 after USD 2.60 in fees.
These examples used no credentials or database.

We used the wheel with development dependencies to apply three migrations to
a separate PostgreSQL 16.16 instance. The first seed inserted ten synthetic
bars. The second inserted none and matched all ten. The exported snapshot
reproduced final equity of USD 100,798.70. The read-only Lab description
exposed only `show`.

In the development environment the [six-account study](../README.md#six-account-study)
produced six synthetic accounts with 118 observations each. The [workflow index](workflows.md)
covers 71 questions and 72 commands. We checked CLI help and listed flags for
57 commands and the script paths for the other 15. This check did not run all studies.

All **14 targeted tests** passed with no skips, including two tests that execute
the Python tutorials directly from Markdown. Across 82 Markdown files the
local link check resolved 1,141 references, including 414 with anchors.

### S2.5 package migration (`970f52d`)

On December 17–18, 2026 the S2.5 migration passed **2,139 tests** with
no skips in 506.78 s, including 17 on an isolated disposable PostgreSQL
16.16 instance. The 33 targeted checks also passed. The local build kept
version 0.1.0 and the same dependency declarations.

- All 266 files under `quant_engine/` matched the wheel built from `1d7fe8e`.
  The 243 implementation submodules shared objects and canonical module names
  through both import paths in the editable install and the installed wheel.
- With Python 3.12.3, NumPy 2.5.3 and pandas 3.0.6, a base-only wheel installation
  outside the checkout reproduced all six DEMO CSV outputs byte for byte and
  matched the pre-migration metrics.
- With the development dependencies, including PyArrow 26.0.1, Joblib 1.6.0 and
  scikit-learn 1.10.0, the wheel replayed all six pre-migration synthetic trials
  (four successes and two expected failures). The earlier forecast archive
  loaded and all 30 predictions across three folds matched.
- The original and regenerated read-only Codex, Claude Code and Antigravity
  launchers returned identical `lab.v1` descriptions. These local launcher
  checks leave native client validation open.

### S2 project identity

On 2026-12-17 the S2 name change passed **34 targeted tests** with no skips
covering daily replay, the experiment CLI, client profiles, Lab tools and MCP
stdio. Compared with `c8e74b4`, the wheel changed only its package metadata,
skill description and wheel record. The Python source digest was unchanged.
Installed outside the checkout with the existing dependencies, the wheel
reproduced the DEMO metrics and six CSV files using the repository's fixture.
All six synthetic trials registered before the rename matched on replay,
including two expected failures. These checks cover local integrations only.

## December 15

On 2026-12-15 revision `deb7244` passed **2,127 tests** with no skips in
429.36 s, including 103 additions and 17 tests on an isolated disposable
PostgreSQL 16.16 instance. An offline wheel installed outside the checkout
reproduced all five JSON reports byte for byte.

- [Phase 28](paper_supervision.md) exercised three missed sessions and
  a separate loss of the local account database with active orders. Fourteen
  installed CLI processes also checked renewal, rejection of stale authority
  and a wrong archive tip, restoration, duplicate delivery and final stop.
  The external adapter received only test responses.
- [LLM18](paper_management.md) reconciled 564 decisions, 321 local orders,
  309 fills and 12 cancellations on 12 accounts. Each recovered one delayed
  receipt and rejected four attempts to reuse old workers. Independent Decimal
  calculations on the raw AAPL and CAT files matched all 376 historical
  observations, targets and terminal amounts exactly. Neither GGUF chose the
  defensive target on any of 51 historical triggers. The risk control vetoed
  normal targets during drawdowns without automatically reducing existing positions.

On 2026-12-15 revision `11d5ffc` passed **2,024 tests** with no skips in
379.13 s, including 58 additions and 17 tests on an isolated disposable
PostgreSQL 16.16 instance. An offline wheel installed outside the checkout
reproduced all 30 CSV files byte for byte.

- [Phase 27](strategy_operation.md) matched 6,616 net and 19,848 strategy
  statements to the cent. Across 612 adaptive allocations the maximum
  difference from an independent continuous solution was below .665 bp.
  Fewer alerts did not guarantee higher net P&L on the 2018 two-stock replay.
- [CE14](empirical_validation.md) froze two structural mixtures and AR(1)
  on 16 first releases. On 25 subsequent paired GDP targets the primary
  structural forecast reduced MAE by .679 percentage points. The paired
  95% interval included zero. Omitting 2020Q3–2021Q2 reversed both the error
  and synthetic utility differences in a retrospective sensitivity check.
- [LLM17](research_teams.md) matched 216 scheduled decisions across a
  restart and an uninterrupted wheel run. Both local models used 6,012
  tokens per arm. The single worker and three-role team achieved identical
  arbitration accuracy within each model, 5/12 and 2/12 respectively.
  This harness study does not extend native LLM2 client coverage.

On 2026-12-15 revision `0e809d7` passed **1,966 tests** with no skips in
369.91 s, including 88 additions and 17 tests on a disposable PostgreSQL
16.16 instance. An offline wheel installed outside the checkout reproduced
the decisions, token counts and numerical results of the two local models
and the rule controls. The four CE13 CSV files matched byte for byte.

- [LLM15](research_code.md) checked 22 isolated executions. Neither local
  model solved the generation or repair tasks. A separate rule check on
  19 archived stocks matched 37,753 training windows after corporate actions.
- [LLM16](agent_discovery.md) verified 149,400 synthetic signal values and
  replayed all 66 successes and six failures. The local models interpreted
  3/12 and 1/12 first-sample outcomes correctly. Exhaustive sign enumeration
  moved six of 54 adjusted results above .05 in a post hoc sensitivity check.
- [CE13](structural_inference.md) matched Julia with independent formulas
  within 4.45e−16. Direct convolution and finer posterior integration
  confirmed all 10,000 coverage flags. At 40% misclassification the two
  priors covered the true informed share in 500/500 and 0/500 samples.

On 2026-12-15 the fixed revision `cac7a34` passed **1,878 tests** with no
skips in 338.79 s, including 17 on an isolated disposable PostgreSQL 16
database. An earlier run spanned a commit and the MCP profile comparison
rejected the changed experiment identity. All four MCP tests passed in
isolation and again on the fixed revision. These are SDK transport checks.

The wheel installed outside the checkout reproduced all 26 CSVs from seven
offline runs byte for byte. See the [structural quotes](liquidity.md),
[TAQ sample](taq_spreads.md), [capacity scenarios](capacity.md),
[policy paths](macro_finance.md) and [SCF exposures](survey_exposure.md).
Independent calculations from the exported trades matched all 1,620
account results and shortfall decompositions, including 1,080 on historical
prices. Neither historical pair supplied dated stock loan terms.

The 2026-12-15 [historical data pilot](history_pilot.md) passed 306 targeted
tests with no skips, including 17 on isolated PostgreSQL. The two selected
stock groups reproduced 12/12 candidates each and reconciled 47,804 daily
rows. Both holdouts stayed sealed. The sample has selection and survival bias.

On 2026-12-15 the code in `c6128b2` passed **1,787 tests** with no skips in
373.00 s, including 78 additions and 17 tests on an isolated disposable
PostgreSQL 16.16 instance.

An installed wheel outside the checkout reproduced all 14 [Phase 25](reliability.md)
CSVs byte for byte, including the two synthetic nulls for each study.
Both the synthetic panel and the local three-stock survivor snapshot replayed
12/12 candidates. The validation winners had DSRs of 0.228 and 0.626.
The final fifth stayed sealed. In a separate 10,000-path check per scenario
the DSR flag fired 9 times under independence and 631 times with cross-sectional
correlation 0.5 and AR coefficient 0.3. The 95% Wilson interval in the latter
design was 5.85%–6.80%.

- [LLM13](evidence_memory.md) compared four recipients of one earlier QAH
  study. Sharing recovered 6/6 citations, including 2/2 adverse findings.
  The conflict probe leaked 0/7 forbidden references. All four research
  conclusions remained inconclusive.
- [LLM14](literature.md) v1 registered a fixed synthetic sample from two abstracts.
  Both rule layouts passed. Each SmolLM2 model answered 3/10 choices correctly
  and completed 0/2 valid proposals. The wheel matched the decisions in all
  six proposals, including token counts, and reproduced the memory
  benchmark scores. The single two-factor declaration had zero attempts.

On 2026-12-15 the code in `a338da3` passed **1,709 tests** with no skips in
423.27 s, including 70 additions and 17 tests on isolated disposable
PostgreSQL 16.16. Earlier full runs exposed clock corrections during mission
wake-up and restart. The final run includes the timer fixes, same-boot and
changed-boot tests, stale-quote checks and expiry after a rejected wake.

The installed wheel ran outside the checkout. With single-threaded BLAS,
all 24 CSVs from Phase 24 and CE9–10 matched the source runs byte for byte.
The wheel also reproduced all six deterministic LLM12 pairs with an empty PATH.

- [LLM12](llm_agents.md#llm12) matched all 36 direct and QAH pairs over two
  repetitions, including all 12 triggered broker recoveries. Per repetition,
  the 135M model followed 3/39 portfolio and 1/9 paper instructions. Risk
  blocked all 48 over-limit requests from the 360M model. No order meant
  no broker interruption to score. An earlier two-repeat run lost
  one pair to a host clock rollback. [Durable timers](architecture.md#mission-duration-and-market-clocks)
  now account for sleep and reattachment without refunding elapsed time. All three LLM2 SDK profiles
  matched six replay outcomes each. No new native client was exercised.
- [Phase 24](empirical_pricing.md) used one revised French archive vintage.
  The 25 training portfolios and 49 held-out industries yielded 29,645
  scored industry-months. The three-factor minus market pricing error was
  +4.18 bp/month, with a paired 95% interval of [−4.19, +8.69].
  The additional daily audit found 60 discrepancies beyond rounding bounds.
- [CE9](investment.md) verified 12 synthetic firms on five grids. The largest
  fine-grid derivative discrepancy was below 5.32e−6. [CE10](asset_demand.md)
  used three of those firm values. Weak or exclusion-violating instruments
  could not enter the flow cases. The maximum relative market-clearing
  error across 11 synthetic cases was below 8.59e−13.

On 2026-12-15 the code in `0ebd15a` passed **1,639 tests** with no skips in
387.18 s, including 95 additions and 17 tests on isolated disposable
PostgreSQL 16.16. [Phase 23](account_integrity.md) used the existing local
2022–24 snapshot. The three-stock survivor subset has 753 sessions and
25 corporate actions. Reconstructed membership covered 1,721 member-days.

Both the fixed set and the dated subset matched their independent decimal
reference every day. The maximum daily engine NAV difference was
8.7312e−11 USD or less. A wheel outside the checkout reproduced both daily
CSV files byte for byte and both economic histories. Two additional worker
exits on opposite sides of the SQLite commit each recovered to one order
and one fill. Historical delivery and execution were simulated.

On 2026-12-15 the code in `23205e1` passed **1,544 tests** with no skips in
318.91 s, including 111 additions and 17 tests on isolated disposable
PostgreSQL 16.16. Python 3.12.3, SQLite 3.45.1, Pydantic 2.14.4,
exchange-calendars 4.13.4 and llama-cpp-python 0.3.38 were used.
The installed wheel ran outside the checkout with an empty PATH.
No external brokerage, data provider or remote inference service was used.

- [Phase 22](paper.md) recovered the same six fills and USD 20.42 in fees
  after losing a broker acknowledgment. A separate CLI stop fenced a blocked
  worker and cancelled two orders before a late open. On the 64-frame local
  historical sample the wheel reproduced both rules' fees and NAV to the cent.
- [LLM11](llm_agents.md#llm11) matched three pairs of deterministic runs and
  three pairs of local model runs across disconnect, restart and stop.
  Only one of nine model choices matched the volatility instruction.
  With the first 62 historical frames, clean and recovered CLI runs each used
  933 tokens, filled nine orders and cancelled three. Their complete broker
  snapshots agreed after normalizing mission-specific order identifiers.
  Market delivery and execution were simulated in every historical check.

On 2026-12-15 the code in `f5402f2` passed **1,433 tests** with no skips in
288.95 s. This includes 114 additions and 17 tests on isolated disposable
PostgreSQL 16.16. The studies ran with Python 3.12.3, NumPy 2.5.3,
pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.15.0+cpu and
llama-cpp-python 0.3.38.

The new checks use synthetic paths, local CPU inference and offline replays.
No provider calls, broker connections or Phase 13 holdout access were needed.

- [LLM9](llm_agents.md#llm9) verified self-review and isolated review on the
  same two tasks. Both deterministic controls finished. Both local model
  configurations agreed on unsupported claims on both tasks and were blocked.
  A process killed after the handoff resumed to eight steps and twelve attempts.
- [21A](advanced_models.md) compared five frozen forecasting rules on the same
  35 dates. All four loss-difference intervals against ridge included zero.
  Neural SDF estimation used an independent synthetic pricing sample.
- [21B](roadmap.md#reinforcement-learning-in-phase-21) and [21C](learning_competition.md)
  include the ten learning checks, with outcomes reported separately by study.
  The [adaptive search](learning_factors.md) reproduced 31,205 events. Joint
  calibration reduced null paths with a rejection from 26 to 8 out of 200.
- [21D](strategy_books.md) reconciled all three books in paid and zero-fee
  replays. Enumerating the binding caps in the minimum-variance KKT system
  independently checked 208 allocations. Maximum differences after rounding
  were 0.667 bp in weights and 1.02e−10 in annual variance.
- [LLM10](llm_agents.md#llm10) matched every deterministic control ledger,
  rejected 39 out of 39 excessive requests and reproduced all three model
  journals during concurrent review. The local model matched its volatility
  instruction only 3 out of 39 times. Process termination after the fourth
  committed intent recovered a matching ledger. Termination during the fourth
  inference kept three intents and stopped without retrying.

An installed wheel outside the checkout ran all nine new examples. Six studies
matched 48 CSVs byte for byte. The two agent examples ran with deterministic
policies and the four strategy journals and summary matched with an empty PATH.
Blocking optional dependencies also preserved the Quickstart's USD 100,798.70
final equity and the MDP, execution and competition examples.

On 2026-12-15 the code in `526c165` passed **1,319 tests** with no skips in
222.45 s. This includes 139 additions and 17 tests on isolated disposable
PostgreSQL 16.16. Python 3.12.3, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1,
Pydantic 2.14.4, Julia 1.13.0 and JSON.jl 1.12.2 ran the studies. A wheel
installed outside the checkout reproduced 29 CSVs byte for byte across CE8
(second Julia depot) and Phase 20. With an empty PATH, the wheel also ran
the scripted notification example and all three Python market studies.

- [LLM8](llm_agents.md#llm8) admitted the original and correction once each.
  A worker exited immediately after the wake commit. Redelivery and
  recovery yielded seven decisions, six calls and twelve attempts. The idle
  subscription had zero activations in the routing benchmark. With effective
  step counts visible, local SmolLM2 completed three of three repetitions.
  The earlier display overstated available steps and all three runs stopped
  at the wake limit. These are development tasks on synthetic notifications.
- [Phase 19](ticks.md) passed Release and ASan/UBSan CTest. On a 65,536-row
  packed synthetic session, median batch times were 24.228 ms in Python and
  .266 ms in C++20. These timings cover header validation only. In a separate check on 4,096
  channels, Python and four concurrent native scans matched all 1,048,576
  expected sequence decisions.
- [CE8](crowding.md) checked eight game designs. Maximum fixed-point error
  was below 6.15e−13 and best unilateral gain below 4.14e−28 USD. In one
  run Julia took 2.28 s including startup and transfer (491 bytes in, 66,847
  out), 913 and .663 ms for first and repeat solves, peak RSS 338 MiB.
- [Phase 20A](book_replay.md) verified all three depths across a gap, late
  message and snapshot. [Phase 20B](venue.md) matched an independent per-price
  FIFO implementation on 832 instructions, 261 matches and 768 local views.
- [Phase 20C](interactive.md) measured both the buyer's and other traders'
  costs on 32 paired synthetic order streams. In a separate [finite population
  study](population.md), zero shocks reproduced CE8 within 2.67e−15. Direct
  optimization of marked losses with SciPy BFGS and complex-step gradients
  matched all 12 analytic deviation gains within 3.33e−14 USD.

On 2026-12-15 the code in `57a4df0` passed **1,180 tests** with no skips in
228.66 s, including 17 on isolated disposable PostgreSQL 16.16. [CE7](equilibrium.md)
and [Phase 18](joint.md) added 70 tests. Python 3.12.3, NumPy 2.5.3, pandas 3.0.6,
SciPy 1.18.1, statsmodels 0.14.6, linearmodels 7.1, arch 8.0.0, Julia 1.13.0
and JSON.jl 1.12.2 ran the studies. A wheel installed outside the checkout with
a second Julia depot reproduced all 10 equilibrium and 16 joint CSVs byte for
byte, including the runs with offline equity and GDP inputs. With Julia off
PATH, 18A and 18B reproduced their summaries and all eight CSVs.

- The Lucas price-dividend ratio matched its closed form within 3.03e−11.
  A separate SciPy root solve for recursive utility recovered all six ratio
  pairs within 7.66e−11. The two household calibrations had clearing, budget
  and optimality errors below 1.78e−13. An independent calculation on four
  quarters of AMZN matched both held-out Euler errors within 2.78e−17.
  The three-stock example uses first-release GDP as a consumption proxy.
- Synthetic option-strip variance differed from .22² by 6.24e−6 or less.
  The 12 fitted discount factors agreed within 1e−11. For all 16,384 paired
  scenario account rows, a separate calculation using forward option prices,
  signed deliveries and compounded cash matched net asset values within
  1.75e−10 USD. Quotes, surveys and market paths were synthetic.
- The 29-release GDP calibration matched the archived CE6 prefix hash and
  all 20 numeric posterior statistics. In both calibrations, the paired
  interval for the absolute forecast error difference included zero.
  The ranking by net consumption equivalent reversed between calibrations.

In one local run the six-tree and exchange Julia processes took 1.44 and
2.27 s including startup, compilation, both solves and transfer. First and
repeat solves took 652 and 6.29 ms for the trees, 1,354 and .44 ms for exchange.
Request/response sizes were 651/4,652 and 379/1,538 bytes. Peak process RSS
was 314 and 356 MiB, respectively.

## December 14

On 2026-12-14 the code in `ac6849b` passed **1,110 tests** with no skips in
200.82 s, including 17 on an isolated disposable PostgreSQL 16.16 instance.
[CE6](economics.md#ce6) added 52 tests. Python 3.12.3, NumPy 2.5.3, pandas 3.0.6,
SciPy 1.18.1, statsmodels 0.14.6, Julia 1.13.0 and JSON.jl 1.12.2 ran the
benchmarks. An installed wheel outside the checkout with a second Julia depot
reproduced all seven CE6 CSVs byte for byte.

- The 49 RBC persistence values matched the CE4 policy within 8.80e−14.
  Five synthetic designs checked dense Gaussian conditioning and recovery.
  The largest 320-period posterior mean errors across both priors were
  .101 or less for persistence and 6.18% or less for innovation scale.
- For each of 30 GDP forecasts, a separate calculation built the joint
  covariance from 2,048 terms of the CE4 impulse response. Dense conditioning
  and integration matched both prior specifications within 2.33e−13 percentage
  points. The frozen AR(1) matched a separate regression within 4.56e−15.
  The [paired MAE interval](economics.md#ce6) included zero.
- Truncating the archive replay at 2021-07-02 00:00 UTC reproduced the first
  27 release rows, 16 forecasts, 32 posterior summaries and 15 scores byte for byte.
  Phase 14 without Julia on PATH reproduced all six files of its 264-update
  offline study and agreed on the 30 target vintages.

In one local GDP run the Julia process took 1.95 s including startup,
compilation, two solves and transfer (638 bytes in, 18,926 out). First and
repeat solves took 788 and 4.2 ms, with 311 MiB peak process RSS. Python
checked the solutions in 6.2 ms and spent 1.67 s on inference and scoring.
These timings were taken alongside the test suite.

On 2026-12-14 at `3c9f6a6`, **1,058 tests passed** with no skips in 149.89 s,
including 17 on an isolated disposable PostgreSQL 16.16 instance. This adds
67 tests since `ed601cb`. An installed wheel outside the checkout ran the
LLM6 rule policy, all five LLM7 development arms and reproduced all 11 files
of the offline Phase 17 policy report byte for byte.

- [LLM6](llm_agents.md#llm6) preserved both failed trials, reproduced all six
  outcomes and kept the time holdout sealed. The registered five-session
  reversal hypothesis was inconclusive after Holm correction.
- [LLM7](llm_agents.md#llm7) ran two held-out synthetic tasks twice across eight
  configurations. All 32 reproduced their trial families. The deterministic
  control passed 4/4. All 28 local-model runs proposed unsupported conclusions.
  The three MCP profiles used SDK sessions. Native client inference was not run.
- [17E–17G](control.md#17e) recovered constant opportunities and checked a
  two-period cost problem by enumeration. With costs and external cash flows
  removed, a separate 40-case check (seed 1707) matched discrete Euler weights
  within 1.2e−7 for both portfolio solvers.
- [17H](control.md#17h) replayed a synthetic path and a 21-session archived
  Tiingo AAPL snapshot. The latter included four fills and two corporate
  actions. Maximum absolute NAV discrepancy was below USD 1.46e−11.

On 2026-12-14 at `5422da2`, **991 tests passed** with no skips, including
17 on a disposable PostgreSQL 16.16 instance. This adds 67 tests since
`3501770`. Python 3.12.3, NumPy 2.5.3, SciPy 1.18.1, Julia 1.13.0 and
JSON.jl 1.12.2 ran the synthetic benchmarks. A wheel installed outside
the checkout with a second Julia depot reproduced the source and input hashes
and numerical diagnostics for all six CE3 grids and both CE5 economies.

- [17A–17D](control.md) reconciled withdrawals and financing, matched the
  additive restriction and checked Merton policies. With 161 nodes and 256
  steps the recursive example had maximum relative value and consumption
  errors of at most 0.00528 and 0.00134, and weight error below 6.24e−6.
- [CE3](economics.md#ce3) cleared assets within 9e−9. Mean interior Euler
  errors declined with grid refinement in both economies. The Huggett maximum increased
  next to the borrowing constraint. Transient mass errors stayed below 1e−12.
- [CE5](economics.md#ce5) verified 12-period response matrices against
  household derivatives within 3.26e−8. Normalized errors against nonlinear
  perturbations stayed below 2.06e−9. Both output errors fell fourfold
  when halving the monetary shock.

| Local run | Julia process incl. transfer | First / repeat solve | Peak RSS | Response | Python verification |
| --- | --- | --- | --- | --- | --- |
| CE3 | 8.49 s | 5.89 / 0.65 s | 464 MiB | 2,165,973 bytes | 102 ms |
| CE5 | 7.21 s | 5.06 / 0.37 s | 449 MiB | 246,900 bytes | 10 ms |

First solves include compilation. These are single-run measurements.
The subprocess total includes both solves, startup and serialization.

On 2026-12-14 at `729738f`, **924 tests passed** with no skips, including
17 on disposable PostgreSQL 16.16. This adds 56 tests since `7d7a5ff`.
Python 3.12.3, NumPy 2.5.3, SciPy 1.18.1, Julia 1.13.0 and JSON.jl 1.12.2 ran
the structural benchmarks. An isolated wheel check with a second Julia depot
matched both input digests and passed the same numerical checks without the
IV or agent dependencies.

- [CE2](economics.md#ce2) reproduced the QuantEcon example at K=7.41787.
  With unit mean labor, the 401-node VFI and EGM rates differed by 0.919 bp.
  EGM cleared capital to 6.64e−8 and had a Bellman sup error of 1.14e−5.
- [CE4](economics.md#ce4) recovered the RBC steady state and checked root counts.
  Halving each shock reduced the maximum linearization error by factors of
  4.002 and 3.989 for RBC and New Keynesian paths respectively.
- [LLM4](llm_agents.md#llm4) retained all 24 synthetic references in 482 bytes
  with grouped evidence. The fixed window recalled one of eight targeted records.
- [LLM5](llm_agents.md#llm5) recovered at four hard-exit boundaries without
  duplicate attempts. A partial batch stopped for reconciliation. A cross-process
  local model run matched the script and CLI on all 12 attempt records.
  The MCP SDK checked read-only denial and single-mission reconnect.

On 2026-12-14 at `1f11fbf`, **868 tests passed** with no skips, including
17 on an isolated disposable PostgreSQL 16.16 instance. This adds 82 tests
since Phase 16A. The Python-only quickstart still closed at USD 100,798.70
with Julia off PATH. The wheel included the solver and both Julia TOML files.

- [CE1](economics.md#ce1) matched the IV slope within 6.27e−14 on 2,016
  synthetic rows. Reversing the input in a second depot preserved the dated
  snapshot digest. A different visible vintage changed the digest.
- [LLM3](llm_agents.md#llm3) reproduced all 12 CLI attempt records in separate
  scripted and local SmolLM2 runs. Four trials succeeded and two failed for
  the expected history limitation. Changing the final receipt's event, usage
  or experiment split triggered rejection against the Lab journal.
- [Phase 16B–16D](derivatives.md#curves-and-forwards) reconciled USD 175 gross
  variation and the terminal payoff, recovered two synthetic volatilities
  with USD 1.28e−14 holdout RMSE, and closed the assigned covered call at
  USD 15,296 with zero shares. These are offline synthetic checks.

On 2026-12-14 at `14b6570`, **786 tests passed** with no skips, including
17 on disposable PostgreSQL 16.16. Phase 16A added 86 tests. The
[synthetic pricing study](derivatives.md#reproduce-the-benchmark) used seed
160401, Python 3.12.3, NumPy 2.5.3, pandas 3.0.6 and SciPy 1.18.1.
Two runs produced byte-identical JSON and CSV files. All 13 checks passed.
The largest standardized covariance and P/Q moment errors were 2.384 and
2.108 standard errors or less.

| Claim | Black–Scholes | Monte Carlo, 262,144 paths | Sampling SE | PDE, 640 × 256 |
| --- | ---: | ---: | ---: | ---: |
| Call | 10.450584 | 10.432414 | 0.028735 | 10.449649 |
| Put | 5.573526 | 5.584985 | 0.016919 | 5.572591 |

For both claims, the RMS sampling standard error across 16 streams scaled
with path count to the power −0.500 (rounded). The empirical RMSE slopes
were −0.515 and −0.417 respectively. Spatial and temporal orders were
2.000 and 2.005. The worst PDE parity error was below USD 1e-12.
These are constant-coefficient model checks. Later phases add synthetic calibration and exercise.

On 2026-12-14 at `0b80c4c`, **700 tests passed** with no skips, including
17 on disposable PostgreSQL 16.16. Phase 15C–15F added 88 tests. The runs
used Python 3.12.3, pandas 3.0.6 and NumPy 2.5.3.

- The [synthetic futures roll](../examples/futures_account.py) ended at
  USD 15,209 after USD 16 in fees. Integer-cent reconciliation was exact.
- [Equity financing](../examples/margin_account.py) produced a USD 874.70
  maintenance deficit. After delayed liquidation, NAV was USD 3,150.95.
  The [order change](../examples/order_replay.py) filled 3, 4 and 2 shares
  before cancellation, charging USD 1.80 in total. The [failed second
  leg](../examples/paired_orders.py) left USD 60 of unmatched exposure in
  concurrent mode and USD 100 in linked mode. These are synthetic rules.
- [Cash parity](../examples/account_parity.py) was exact on the synthetic
  round trip. On the local three-stock snapshot, 2022-01-03 through
  2022-01-07, six fills and daily positions matched. The maximum absolute
  monetary difference was USD 7.28e-12. This offline check used cent
  prices and no corporate actions. It does not validate broker rules or
  real futures execution.

On 2026-12-14 at `8c62f1e`, **612 tests passed** with no skips, including 17 on
disposable PostgreSQL 16.16. The [LLM2 benchmark](../examples/lab_clients.py)
matched the original CLI experiment ID and all 12 attempts on four paths.
Each resumed after two trials, preserved four successes and two expected failures,
matched six replays and denied one holdout request. The three MCP SDK 2.3.0
profiles took 3.22 s (Codex), 3.09 s (Claude Code) and 3.54 s (Antigravity).
The installed Codex 0.177.3 App Server discovered the skill and four tools
and completed the same task in 6.37 s. These are single local timings with
different startup costs. No model calls were made. Neither `claude` nor `agy`
was installed on PATH. [Separate isolation checks](llm_agents.md#外部客户端)
confirmed that same-user file access remained possible after tool denial
and blocked both probes under the tested bubblewrap mounts.

On 2026-12-14 at `01a5cc0`, **605 tests passed** with no skips, including 17 on
disposable PostgreSQL 16.16. The [LLM1 benchmark](../examples/lab_tools.py) matched
the CLI declaration, four successes, two insufficient-history failures and
all six replays. The input digest and all 12 outcome hashes also matched a
pre-change run at `8cd53de`. One unauthorized request produced a denial event
with no result or attempt. On Python 3.12.3, NumPy 2.5.3, pandas 3.0.6,
PyArrow 26.0.1 and Pydantic 2.14.4 the five CLI processes took 3.29 s and
the eight tool requests took 5.31 s in one local run. Model cost was zero.
These were synthetic subprocess checks. No external client or autonomous
model participated.

## December 13

On 2026-12-13 the Phase 15B suite passed **576 tests**, including 17 on
disposable PostgreSQL 16.16, with no skips. The [synthetic IDX check](../examples/futures_inputs.py)
at `6a8a33c` used Python 3.12.3 and pandas 3.0.6. The front contract changed
from March to June while the [separate four-mark schedule](backtesting.md#variation-margin-check)
kept the March position through final settlement. Long two and short three
matched the hand totals of USD +175.00 and −262.50 exactly. An independent
integer-cent calculation matched all 1,000 seeded cases (seed 151502).
This verifies synthetic inputs and arithmetic only. Real venue schedules,
futures fills, collateral and ledger reconciliation were outside that input check.

On 2026-12-13 at `12b1d76`, the existing CLI reproduced the
[synthetic baseline for LLM1](llm_agents.md#首个验收任务). Two calls ran
two and four trials respectively. Replay matched all four successes and
both insufficient-history failures. This checks the offline benchmark only.
At that revision external clients, the tool contract and QAH were still planned.

On 2026-12-13 the Phase 15A suite passed **556 tests** with disposable PostgreSQL
16. We paired the original and contract-aware replays on the local three-stock
Tiingo snapshot (753 sessions in 2022–2024,
25 corporate actions). The terms were synthetic. With 5 bp slippage, both
buy-and-hold and targets rotating 15%, 30% and 45% weights every 21 sessions
matched exactly across orders, fills, positions, fees, cash and NAV.
Independent ledger reconstruction differed by at most USD `2.91e-11`.

On 2026-12-13 a manual check at `6a43650` compared the Python 3.12.3 Phase 14E
IV slope with a separate Julia 1.13.0 calculation using only its standard
library. On the balanced synthetic panel (2,016 rows, seed 1415) the absolute
difference was `6.31e-14`. This checked a point estimate only. [CE1](economics.md#ce1) automated this estimate. Cross-language covariance checks remain open.

On 2026-12-13 the Phase 14 suite passed **525 tests** with disposable PostgreSQL
16. At `40fdc9f` the offline FRED study reproduced 264 paired forecasts across
30 target quarters. Early and late updates gave different comparisons with
the baseline. See the [economics guide](economics.md) for the error intervals,
outliers, prefix checks, SEC reconciliation and limits of the synthetic policy
and demand studies.

On 2026-12-13 the Phase 13 suite passed **509 tests** with disposable PostgreSQL
16. At `24d5754` both the synthetic study and the offline three-stock Tiingo
study reproduced all 13 trials. Validation retained the baseline in both.
Two accounts per study reconciled over 58 and 149 holdout sessions respectively.
See [settings, diagnostics and sample limitations](experiments.md#phase-13g--冻结留出与账本核对).

On 2026-12-13 the Phase 13A suite passed **457 tests** with disposable PostgreSQL
16. In separate offline checks the registry reproduced four synthetic successes,
two expected failures and four successful trials on a local Tiingo snapshot.
See the [experiment guide](experiments.md) for the split and the limits of this check.

On 2026-12-13 the Phase 12 suite passed **442 tests** with disposable PostgreSQL
16. The full pricing study used synthetic returns. A local three-stock Tiingo
snapshot supported only the spanning and SDF study after reserving a benchmark
and a held-out stock. See [study settings and limits](asset_pricing.md).

On 2026-12-13 the Phase 11 suite passed **428 tests** with disposable PostgreSQL
16. The default econometric study also ran on synthetic bars and a local
three-stock Tiingo snapshot. The latter was a validation-only exercise on
selected survivors. Neither exercise establishes predictive or causal effects.

On 2026-12-13 the Phase 10.5 suite passed **386 tests** on WSL with disposable
PostgreSQL 16. Provider requests were separate from automated tests. See the
[real-data guide](real_data.md) for online samples and remaining coverage limits.

## December 12

At the Phase 10 baseline (`b064002`, 2026-12-12), the WSL suite passed **370 tests**
with disposable PostgreSQL 16. The offline configuration with all Python extras
passed **354** and skipped **16** database tests. These are dated local observations,
not a CI badge or a claim about later commits. A [historical AAPL check](tiingo.md#august-2020-aapl-reconciliation)
used offline data. Live Tiingo verification passed on 2026-12-13.

The following commands apply to that historical baseline. For the current suite,
use the [validation checklist](publishing.md#validation).

```bash
.venv/bin/python -m pip install -e ".[test,ml,database,econometrics]"
.venv/bin/python -m pytest -q
```

For PostgreSQL follow the [isolated test setup](datasets.md#tests-and-current-limitations).
The synthetic CLI smoke test and six-account example are in the [README](../README.md).
Dependency locking and automated cross-platform validation remain open.
