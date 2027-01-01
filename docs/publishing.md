# Versioning and distribution checks

## Project identity

Use **QFE Infra** for the project and **Quantitative Finance & Economics Infrastructure**
for the full name. S2 changed the display name from Quant Research Lab.
S2.5 changed the distribution
from `personal-quant-engine` to `qfe-infra`. The historical tag `v0.1.0`
identifies the initial implementation in `f500387`. Keep that tag intact.
See the [distribution version](#distribution-version) for the current source.

| Use | Preferred | Compatibility |
| --- | --- | --- |
| Distribution in dependency files | `qfe-infra` from the checkout or a built wheel | Replace `personal-quant-engine` explicitly |
| Python | `from qfe_infra import Backtest` | `from quant_engine import Backtest` |
| Daily CLI | `qfe` or `python -m qfe_infra` | `python -m quant_engine` |
| Other CLIs | `python -m qfe_infra.datasets` and similar modules | `python -m quant_engine.datasets` and the original module commands |

Install in a fresh environment where possible. Both distributions would own
the same implementation files. To migrate an existing environment, record its
extras and versions, stop workers and use that environment's interpreter from
the checkout. Adjust the extras below to match your installation.

```bash
python -m pip uninstall personal-quant-engine
python -m pip install -e ".[research,ml]"
python -m pip check
qfe demo
```

### Moving from 0.2.0 to the S7 checkout

The installed distribution is still named `qfe-infra`. The 0.3.0 source
includes the S7 changes. Record the commit and wheel hash for local builds.

- **Python and archives.** [Implementation modules](../src/qfe_infra/) now
  live under their public names. New objects record `qfe_infra.*` as their
  defining modules. The [compatibility package](../src/quant_engine/) resolves
  old imports and trusted Pickle and Joblib class references to the same types.
  Keep both packages in source builds. A class alias cannot migrate an
  incompatible object schema or reproduce a prior numerical environment.
- **Client workspaces.** New profiles use `qfe-lab` and `qfe_lab`. Retain
  existing profiles or generate a separate [legacy profile](llm_agents.md#client-identifiers)
  for a client with pinned permissions. Launchers contain absolute paths.
  If the checkout moves, recreate the environment at its new path and
  generate fresh profiles. Preserve earlier task directories and journals.
- **Native libraries.** The [tick scanner](ticks.md) accepts both generations
  of the v1 ABI. Rebuild in a fresh directory after moving a checkout.
- **Configuration.** Existing `QUANT_*` environment variables, database names
  and protocol versions retain their meanings. See [configuration](configuration.md)
  and the [S7 upgrade checks](validation.md#s7-project-identity-and-compatibility).
- **Research records.** Preserve historical names, revisions and IDs.
  The [registry](../src/qfe_infra/experiments/registry.py) records the Git
  revision at declaration. The [source digest](../src/qfe_infra/experiments/archive.py)
  now covers the Python implementation under `src/qfe_infra`. The original
  digest and dependency checks still apply to every replay.

## Replaying earlier results

Keep the original wheel or source revision, dependency versions and inputs
with each study. The distribution version alone cannot identify local builds.
Stop writers before copying a full experiment directory, including its
database and input and result tables. Inspect the copy with
`python -m qfe_infra.experiments --root "$copy" show "$id"`.

- For an exact replay use the original trusted environment on the copy.
  `python -m qfe_infra.experiments --root "$copy" replay "$id"` appends new
  attempts and compares them with the original outcomes, including failures.
  The registry rejects a changed source digest or tracked dependency version
  before adding attempts. Keep the original fingerprints intact.
- To evaluate a code change, declare the same inputs and settings in a separate
  registry. Compare input digests, trial definitions, statuses and outcome
  hashes. For portfolio replays also compare orders, fills, cash and positions.
  [Opening-price checks](backtesting.md#account-and-cost-assumptions) can
  change which orders fill in earlier multi-security studies with slippage.
- Resume a [running research mission](llm_agents.md#llm5) with its original
  environment, grants and adapter. Check expiry and outstanding effects before
  continuing. Never start a second worker to retry an unconfirmed effect.

## Scope and provenance

[Apache-2.0](../LICENSE) covers the original QFE Infra code, documentation,
examples and synthetic fixtures in this distribution. The license and
[notice](../NOTICE.md) travel with the source archive and wheel. Keep them
together when redistributing the package. Follow section 4 of the license
for modified versions and attribution. The inventory below describes the
current snapshot. External data, weights, publications and dependencies
remain subject to their own terms.

Use the [contribution guide](../CONTRIBUTING.md) to check the origin and
DCO sign-off of new contributions. [CITATION.cff](../CITATION.cff) provides
a suggested academic citation. Citation is voluntary.

| Material | Evidence and scope | Disposition for a public release |
| --- | --- | --- |
| Daily bar engine | [N1–N7](native_replay.md) replaced the early replay internals. The [initial migration](migration.md) documents the origins of the API. | Keep attribution and exclude companion files. The [source comparison](#daily-engine-comparison) closes the engineering review of this component. |
| Literature evidence | The [v2 cards](literature.md#文献与版本) contain original summaries, bibliographic metadata and locators. The excerpt fields are empty. | Preserve the references. Keep prior studies with their original revision. The new cards, plans and citations have different digests. |
| Market facts and results | The [three-security example](historical_universe.md#真实样本的依据和边界) records selected public facts. The [AAPL ledger](tiingo.md#august-2020-aapl-reconciliation) reads prices from the user's verified snapshot. Its tests use fictitious prices. | Exclude provider archives, account journals and research snapshots. Check [data terms](tiingo.md#licensing-and-verification) before storing inputs or sharing [research results](research_evidence.md). |
| Synthetic fixtures | The ten DEMO bars date to `f500387`. The packaged copy arrived in `970f52d`. The instrument and futures JSON examples label their inputs synthetic. | Include the reviewed examples and test fixtures. Review new files individually. |
| Numerical references and native code | [QuantEcon comparisons](economics.md#ce2) reproduce parameters and numerical benchmarks. The C++20 [tick and replay modules](../native/CMakeLists.txt) use project headers and the standard library. | Retain method citations. No upstream source tree was identified in these components. Check any future copied source and required notices separately. |

### Daily engine comparison

The initial commit `f500387` names *Successful Algorithmic Trading* by
Michael Halls-Moore. The locally supplied book and 44 companion Python
files (37 distinct by content) were available after S6. No edition number
or explicit redistribution terms for the code were found in those materials.
The comparison was local. Neither the book nor the scripts are build inputs.

- Compared the initial tree, S6 at `1fe9f75` and the replacement through
  `ac3b0de`. The scan covered tracked Python files, including early examples,
  strategies, performance metrics, parameter searches and tests. No complete
  file matched by bytes and no complete function or class matched by Python
  syntax tree with source positions omitted in any of those revisions.
- Longest contiguous matches of Python names, operators, numeric tokens
  and strings were 40, 39 and 18 tokens respectively. The S6 match involved
  strategy and portfolio construction. The later match consists of NumPy
  and pandas imports and the Sharpe function signature. Remaining matching
  statements include invoking strategy and snapshot callbacks and setting
  up account fields through the compatibility methods.
- The replacement follows the [replay contract](native_replay.md#n1).
  Preserve the public interfaces and attribution. No companion file is
  proposed for redistribution. This review concerns the current source,
  without changing earlier commits or the original tag. Similarity checks
  describe observed matches and cannot establish authorship or license terms.

### Dependency scope

[Python dependencies](../pyproject.toml) are installed separately. The
[Julia manifest](../src/qfe_infra/economics/julia/Manifest.toml) includes
22 entries. The five external packages pinned by tree hash are JSON 1.12.2,
Parsers 3.0.0, PrecompileTools 1.3.4, Preferences 1.6.1 and StructUtils 2.11.1.
Their installed license files contain MIT terms. The distributions contain
the manifest and project Julia sources. Bundling dependency source, wheels,
native libraries or a Julia depot would require a separate inventory.

## Files to review

- Include `src/qfe_infra/`, `src/quant_engine/`, `native/`, `tests/`, `examples/`, `docs/`, `README.md`,
  `AGENTS.md`, `pyproject.toml`, `.gitignore`, `LICENSE`, `NOTICE.md`, `MANIFEST.in`,
  `CITATION.cff`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `CHANGELOG.md`, the six verification scripts in `tools/`,
  the branch rules, contribution templates and four reviewed workflows in
  `.github/` in the source distribution. This allows the release tests to run in the unpacked archive.
  Include the nonsecret `.env.example` template and packaged SQL migrations too.
- Exclude virtual environments (including `.venv.before-rename/`), generated package
  metadata, caches, credentials, and ordinary run outputs.
  Exclude all local `market_data/` content, including original provider responses
  and snapshots. Keep database dumps/backups out of Git too; custom backup/export
  locations are not automatically covered by default ignore rules. PostgreSQL
  server data is stored separately from the repository.
- The legacy `draftpaper.ipynb`, `requirements.txt`, and `code_reference/` are not
  included in the current WSL checkout. Review them separately if reintroduced;
  notebooks may contain saved outputs and extra dependencies, and the legacy
  requirements snapshot must not be presented as the engine's dependency lock.
- Do not ignore all CSV files: synthetic examples and test fixtures belong with
  the code. Real market datasets need separate size and permission reviews.
- Inspect notebooks, configuration, and metadata for secrets and personal or
  absolute local paths. Check earlier commits for sensitive content even if the
  files have since been deleted.
  A text scan is not a complete security audit.
- For [LLM agent work](llm_agents.md), keep private prompts, tool payloads,
  model responses, mission logs, checkpoints, retrieved material and account
  records out of Git. Review synthetic fixtures and redacted traces separately.
  Check client configuration, credentials and data permissions before sharing
  any research input with an external model service.

## Distribution version

The [0.4.0 release](validation.md#public-release-040) adds [method discovery](capabilities.md),
[policy experiments](policy_experiment.md) and [independent checks](verification.md).
The [0.3.0 release](../CHANGELOG.md#030) introduced the
[issuer studies](corporate_finance.md), [flagship project](../examples/monetary_policy_to_execution/README.md)
and [model transfer workflows](replication.md). The [local upgrade checks](validation.md#local-preparation-of-040)
cover Python 3.11, 3.12 and 3.13. The [0.2.0 release](validation.md#public-release-020)
predates these studies. The earlier [TestPyPI candidate](#testpypi-rehearsal)
also predates the standalone policy experiment.
To evaluate a specific build, install the [checked wheel](getting_started.md#evaluate-a-candidate)
and obtain matching examples, tests and optional native sources from the
source distribution. Both files must match the same build record.

### Manage versions and release notes

Use a canonical public [Python version](https://packaging.python.org/en/latest/specifications/version-specifiers/).
A candidate such as `0.2.0rc1` sorts before `0.2.0`. Use the plain version
for Python and citation metadata. Reserve the leading `v` for Git tags.
A candidate and a final version have distinct filenames and metadata.
Keep the [package description](pypi.md) usable outside GitHub. PyPI
receives this file as Markdown in the distribution metadata. Use full
URLs for links there and keep checkout-relative navigation in the
[repository README](../README.md).

1. Set `project.version` in [pyproject.toml](../pyproject.toml). Mirror it
   in the [source version](../src/qfe_infra/_version.py) used by both
   imports and replay reports, and in [CITATION.cff](../CITATION.cff).
   Check the [CFF schema](https://github.com/citation-file-format/citation-file-format/blob/1.2.0/schema.json)
   if citation fields change. Record dates and identifiers only when assigned.
2. Put the matching `## X.Y.Z` or `## X.Y.ZrcN` entry first in
   [CHANGELOG.md](../CHANGELOG.md). Reserve level two for versions in
   descending order. Use level three for changes, migration guidance,
   known limitations and verification. Keep earlier entries intact.
3. Check that the [standalone study](../examples/policy_to_portfolio/requirements.txt)
   accepts the new version so installing its extras keeps the checked wheel.
   Commit the intended snapshot and run the checks below. The builder
   checks the version references and study requirement in the archived commit. Record
   the commit and digests even when the version has stayed the same.
   For a new candidate or final version, update the references and
   rebuild from that commit. Renaming earlier files leaves stale metadata.
4. Review the [source inventory](#scope-and-provenance), [validation
   record](validation.md), [historical findings](validation.md#s6-source-and-distribution-checks)
   and [security contact](../SECURITY.md). Confirm intended audiences,
   exact revision and unresolved limitations before any distribution.
   Creating a tag, publishing a GitHub Release and uploading to a package
   index each require a separate maintainer decision.

## Check a local build

Use Bash, Git and a trusted checkout with Python 3.11 or later. The
[checker](../tools/check_release.py) reads the tracked snapshot at
`HEAD` and ignores uncommitted edits. Start with a clean checkout.
The optional `--expect-version` stops a build of the wrong version.
Use a new output directory for every run.

```bash
git status -sb
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[release]" "pytest>=8"
python -m pytest -q tests/test_release.py tests/test_verify_workflow.py tests/test_dco.py tests/test_testpypi.py tests/test_publication.py

work=$(mktemp -d)
python tools/check_release.py "$work/dist" --expect-version 0.4.0
(cd "$work/dist" && sha256sum -c SHA256SUMS)
python -m twine check --strict "$work"/dist/*.whl "$work"/dist/*.tar.gz
python -m venv "$work/installed"
"$work/installed/bin/python" -m pip install "$work"/dist/*.whl
"$work/installed/bin/python" -m pip check
checker="$PWD/tools/smoke_release.py"
(cd "$work" && installed/bin/python -I "$checker" "$work/dist")
```

| File | What to review |
| --- | --- |
| `*.whl` | Installable Python package, entry point, resources, license and notice. |
| `*.tar.gz` | Python source distribution with project metadata and the reviewed source tree. GitHub's automatic source snapshots are separate files. |
| `release-notes.md` | Draft for the current version, with source and documentation links pinned to this commit. |
| `build.json` | Commit, version, license, toolchain, file counts and digests for the two distributions and notes. |
| `SHA256SUMS` | SHA-256 of the four other files. A recipient needs a trusted copy of the checksums to establish integrity. |

The builder rejects unrecognized paths, compares every tracked file with the
source distribution and checks SPDX metadata, license files, entry points and
wheel RECORD hashes. The wheels built directly from Git and from the source
distribution must be byte-identical within one toolchain. The build uses the
commit timestamp for `SOURCE_DATE_EPOCH`. Source archive bytes can differ
between builds. [Twine](https://twine.readthedocs.io/en/stable/#twine-check)
checks the distribution descriptions locally.

The [installed wheel check](../tools/smoke_release.py) compares the SHA-256
recorded by pip for the local wheel with the file and build report. It checks
the package and replay versions, import identity, one DEMO purchase, fees
and final equity. It compares the Python API metrics with `qfe demo`,
`python -m qfe_infra demo` and the compatible `quant_engine` command.
It uses only the base installation and synthetic data.

## Automated verification

Both verification workflows run on pull requests, pushes to `main` and
manual dispatch. Both use pinned actions and read-only repository permissions.
Neither creates tags, uploads artifacts or publishes a package.

The [core regression](../.github/workflows/core.yml) runs the `core` job on
Ubuntu with Python 3.12. It installs `.[econometrics,ml,test]`, checks the
dependencies and uses pytest discovery under `tests/`. New offline modules
run by default. The workflow excludes named files for the distribution
matrix and files requiring optional runtimes, libraries or host facilities.
It deselects one Julia-dependent example in the public capabilities tests.
The remaining tests must run without skips. See
[where a new test runs](../CONTRIBUTING.md#where-a-new-test-runs).

To reproduce the check, use a clean Linux checkout with an active virtual
environment and local socket pairs available for MCP stdio. Set
`export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and
`export RUNNER_TEMP=$(mktemp -d)`. Run the three shell steps in order from
the repository root using Bash. The final step inspects `$RUNNER_TEMP/core.xml`
for skips even when pytest exits successfully.

The [distribution workflow](../.github/workflows/verify.yml) repeats the targeted
checks, build, checksum verification, strict metadata check and clean wheel
installation on Ubuntu with Python 3.11, 3.12 and 3.13. On pull requests a
separate job reads the [sign-off checker](../tools/check_dco.py) from the
target commit and checks the contributor's actual tip with complete history.
For each supported Python version, the workflow copies the
[flagship](../examples/monetary_policy_to_execution/README.md) outside the
checkout and generates a 16-quarter archive. It removes the generator,
compares the two reports byte for byte and runs the standard-library audit.
The Python 3.12 job also copies the [standalone project](../examples/policy_to_portfolio/README.md)
outside the checkout, installs its extras, rechecks the wheel identity and
audits six accounts. The [branch rules](../GOVERNANCE.md#maintaining-the-branch-rules)
require the three distribution jobs, `core` and `dco` on pull requests.

Run the [full regression](#validation) separately for wider changes. The
core job requires no private data, provider access, PostgreSQL, Julia, native
build or language model. Record those integrations separately when relevant.

## Production releases

Once both [verification workflows](#automated-verification) pass on the
latest push to `main`, run [**Production distribution**](../.github/workflows/publish.yml)
manually on that branch in GitHub Actions. For every operation, enter the
reviewed tip's full 40-character SHA as `commit` and the exact final version
`X.Y.Z` as `version`. Release candidates such as `0.2.0rc1` are ineligible.
The workflow has no repository write access and never creates tags or releases.

### Configure trusted publishing (5.3)

In [PyPI account settings](https://pypi.org/manage/account/publishing/),
add a [pending GitHub publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for the first release. This leaves the name available until publication.
For an existing project, use its own publishing settings. TestPyPI has a
separate registration and workflow.

| Field | Value |
| --- | --- |
| Project | `qfe-infra` |
| Owner | `Weittgenstein` |
| Repository | `qfe-infra` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

The [GitHub environment](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments)
`pypi` allows only the `main` branch and requires approval by `Weittgenstein`.
Self-review lets the sole maintainer approve a run they started. Administrator
bypass is disabled. Only the upload job can request an OIDC token. It runs
with `id-token: write` as its sole permission.

### Prepare, publish and verify

1. Leave `operation` at `prepare` and `manifest_sha256` blank. This builds
   both distributions, tests a clean wheel installation and saves the
   [five checked files](#check-a-local-build) as the Actions artifact
   `checked-<run_id>-<run_attempt>` without publishing. Review the files
   and retain the 64-character SHA-256 of the **SHA256SUMS file itself**
   from the `prepare` run's step summary. Use that value for `manifest_sha256`
   in both subsequent operations.
2. With separate maintainer approval for each action, create the tag
   `vX.Y.Z` at the reviewed commit, then publish a final GitHub Release
   for that tag. Before publishing the release, attach exactly the five
   files extracted from the reviewed artifact. Preserve their names and bytes.
3. After a separate decision to upload to PyPI, select `publish`. Check the
   commit, version and manifest digest before approving the deployment.
   After approval the job checks the branch, tag, release status, five
   public files and PyPI version again. It sends only the wheel and source
   distribution to PyPI. Upload is restricted to the first attempt of a
   fresh dispatch. If it fails, inspect the index before another decision.
4. Verification runs automatically after upload. It checks both PyPI files
   against the build record and tests the installed wheel. If verification
   fails, use `verify` with the same inputs to repeat the checks without
   uploading. Investigate incomplete uploads or conflicting digests before
   taking further action.

If `main` has moved, use the local checks below for the earlier release.
Extract the reviewed artifact into `checked/`. Compare
`sha256sum checked/SHA256SUMS` with the saved digest, then run
`(cd checked && sha256sum -c SHA256SUMS)`. The following commands query
PyPI at different stages and never upload files.

```bash
# Before upload, require HTTP 404 for this version.
python -I tools/check_pypi.py --check-absent checked/build.json

# After upload, verify and download both files to a new directory.
work=$(mktemp -d)
python -I tools/check_pypi.py checked/build.json "$work/remote"
```

An existing version blocks upload even if a file is missing or yanked.
HTTP 404 only describes the response at the time of the check. It cannot
reserve a version or establish that deleted filenames can be reused.

## TestPyPI rehearsal

The separate [candidate workflow](../.github/workflows/testpypi.yml) uploads
a public release candidate to [TestPyPI](https://test.pypi.org/) only.
It runs on manual dispatch. Pushing to `main` runs verification only.
For `0.2.0rc1`, use the [recorded hashes and installation results](validation.md#testpypi-candidate)
to check the published files. Repeat the readback without another upload.

### One-time configuration

Register a [TestPyPI account](https://test.pypi.org/account/register/)
and complete email verification and two-factor authentication. In
[Publishing](https://test.pypi.org/manage/account/publishing/) add a
[GitHub pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for a new project. For an existing project, use its own publisher settings.

| Field | Value |
| --- | --- |
| Project | `qfe-infra` |
| Owner | `Weittgenstein` |
| Repository | `qfe-infra` |
| Workflow filename | `testpypi.yml` |
| Environment | `testpypi` |

Restrict the GitHub environment to the `main` branch. Only the isolated
publish job can request an OIDC token. It uses no repository checkout,
long-lived credentials or user-supplied destination. A pending publisher
does not reserve the project name.

### Run and verify

1. Review the intended commit on `main` and its successful distribution
   checks. Confirm the candidate name, version and package contents before
   making them public. For a rerun, inspect the existing TestPyPI files first.
2. In GitHub Actions select **TestPyPI candidate** and **Run workflow**.
   Select `main`, give the full reviewed commit ID and the exact candidate
   version from `pyproject.toml`. A branch or version mismatch fails the build.
3. Keep the run's checked artifact and `build.json`. The build job validates
   both distributions and tests the wheel. The upload job receives those
   files by artifact ID, checks the digests and sends only the wheel and
   source distribution to `https://test.pypi.org/legacy/`.
4. The verification job compares both remote metadata digests and both
   downloaded files to this run's build record. It also resolves the wheel
   by exact version from the TestPyPI simple index with dependencies disabled.
   The index wheel must match the verified download before installation.
   The fresh environment uses the normal dependency index for NumPy and
   pandas and checks the API, both module names and the CLI.

If the upload succeeded but verification failed, rerun only the failed
verification job. To repeat the readback locally, start with the original
checked artifact extracted into `checked/` in a trusted checkout.

```bash
work=$(mktemp -d)
(cd checked && sha256sum -c SHA256SUMS)
python -I tools/check_testpypi.py checked/build.json "$work/remote"
python -m venv "$work/installed"
"$work/installed/bin/python" -m pip install "$work"/remote/*.whl
"$work/installed/bin/python" -m pip check
"$work/installed/bin/python" -I tools/smoke_release.py "$work/remote"
```

A local rebuild can change the source archive hash. Preserve the original
record and investigate missing or conflicting files before any further
upload. Keep the [test index separate from production dependencies](https://packaging.python.org/en/latest/guides/using-testpypi/).

## Validation

Follow the [checkout and wheel instructions](getting_started.md) with fresh
Linux environments. Run the [standalone strategy](extensions.md) from outside
the checkout and verify the bundled demo against its ledger. Check the
[six-account study](../README.md#six-account-study) with its own extras.

For regression testing in the checkout, install the test dependencies and
the scientific stack. The `advanced` extra includes the estimators, optimization
and research libraries. Include `specialists` to exercise the optional
pricing, demand and funding backends. Use the [CPU installation instructions](workflows.md#learning-and-stochastic-control)
if needed.

```bash
python -m pip install -e ".[advanced,database,specialists,test]"
python -m pip check
python -m pytest -q
```

Full integration coverage requires the [Julia depot](economics.md#ce1),
[CMake and a C++20 compiler](ticks.md), [Bubblewrap on Linux](isolated.md)
and a [disposable PostgreSQL database](datasets.md#tests-and-current-limitations)
named `quant_test_*`. Prepare these before running pytest. Never point integration tests at a research database. Record
missing prerequisites and skips. The offline tests use synthetic provider
responses. Keep [model-backed and native client checks](llm_agents.md#外部客户端)
separate from the Python suite.

A live download consumes provider requests. Do not publish downloaded data as
test fixtures. Review shared results for licensed data and personal paths.
Documentation changes do not create a tagged release.

Review staged files with `git diff --cached --stat` and `git diff --cached` before
committing. Ignore rules do not remove files already in Git history.
If a secret has been exposed, revoke it immediately. Removing a file leaves
previous commits intact.

## Portability and reproducibility

- Recreate virtual environments on each machine and after project-path changes.
- Use relative repository links in documentation and configurable data paths.
- Check both import names even when the outer directory changes.
- Check the [validation record](validation.md) against the current checkout.
  Record skipped integrations separately from successful tests. Automated cross-platform
  verification and a dependency lock remain pending.
- Reproduce the [Julia benchmarks](economics.md#ce1) in a clean environment.
  Check the manifest for local paths and exclude downloaded packages and compiled caches.
- Report scripted runs, model-backed evaluations and client compatibility
  separately. Include versions, budgets, failure counts and skipped paths.
- Back up private data and important experimental results separately; ignored
  files are not synchronized by Git.
