# Installation and first run

[Home](../README.md) · [Configuration](configuration.md) · [Write a strategy](extensions.md) · [Research workflows](workflows.md)

Use Python 3.11 or later and Bash. Pick one installation path per environment.
Installation may download build tools and dependencies. The first replay
runs offline on a CPU.

| Intended use | Installation |
| --- | --- |
| Build a research or trading project | [Install from PyPI](#install-from-pypi), [pin a revision](#install-a-specific-revision) or [install a wheel](#install-a-wheel-in-a-separate-project). Write your own code outside the checkout. |
| Reproduce an example | [Copy the policy study](#build-a-separate-research-project), [compare six accounts](../README.md#six-account-study) or [run the integrated study](../README.md#from-monetary-policy-to-market-execution). Use the matching source archive for scripts. |
| Change the implementation | [Use an editable checkout](#install-from-a-checkout) and follow the [contribution guide](../CONTRIBUTING.md#develop-and-verify). |

If this environment already has `personal-quant-engine`, follow the
[migration instructions](publishing.md#project-identity) first. The two
distributions share files.

For [From Monetary Policy to Market Execution](../examples/monetary_policy_to_execution/README.md),
install the [source tree](#install-from-a-checkout) or a
[matching wheel](#install-a-wheel-in-a-separate-project). The study
first appeared in 0.3.0. Copy the scripts from the source distribution
that matches your installation.
The stock portfolio, index puts and independent audit run offline without
extras. Start from the two release archives before adding a structural
solution or a separately authorized analyst.

## Install from PyPI

The [quickstart](../README.md#quickstart) installs the latest compatible
release. Check the installed version before choosing an example.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install qfe-infra
python -m pip check
python -c "from importlib.metadata import version; print(version('qfe-infra'))"
qfe demo --output-dir runs
```

With [0.4.0](../CHANGELOG.md#040), run `qfe capabilities search HANK`
to [compare household models](capabilities.md). The base package supports
discovery. Each method lists its own runtime requirements. If your
installed version predates 0.4.0, use `python -m pip install "qfe-infra==0.4.0"`
in a fresh environment for the [sixth-cycle workflows](cycle_six.md).
Use the [matching source archive](https://github.com/Weittgenstein/qfe-infra/releases/tag/v0.4.0)
for the examples and [verify the files](validation.md#public-release-040).
Record the Git revision or wheel digest alongside the version.

Pin `qfe-infra==0.3.0` to reproduce [that release's studies](../CHANGELOG.md#030).
For a historical [0.2.0 study](https://pypi.org/project/qfe-infra/0.2.0/), use
`python -m pip install "qfe-infra==0.2.0"` in a fresh environment,
take the examples from the [matching source archive](https://github.com/Weittgenstein/qfe-infra/releases/tag/v0.2.0)
and [verify the files](validation.md#public-release-020). The earlier
[`0.2.0rc1` build on TestPyPI](validation.md#testpypi-candidate) predates
the standalone policy study. Keep the two indexes separate.

## Install a specific revision

Use a GitHub source archive to install a development snapshot without
a local Git checkout. Start in your own project directory. The example pins
a development snapshot after the TestPyPI rehearsal. Substitute the full
commit ID for your study.

```bash
revision=db16e3003450d9efd0762bfb5ba00659767eadf9
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "https://github.com/Weittgenstein/qfe-infra/archive/${revision}.zip"
python -m pip check
qfe demo --output-dir runs
```

Record the commit, Python and dependency versions, input digests, calibration
and data vintage alongside the results. Multiple commits can share the same
package version. See [replaying earlier results](publishing.md#replaying-earlier-results).

## Install from a checkout

Use a checkout when you need the examples, tests, C++ sources or Git history.
If you already have the repository, start in the directory containing
[pyproject.toml](../pyproject.toml) and skip the first two lines.

```bash
git clone https://github.com/Weittgenstein/qfe-infra.git
cd qfe-infra
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
qfe demo --output-dir outputs
```

This installs the base package in editable mode. Edits to Python source take
effect on the next invocation. Reinstall after changing dependencies, package
metadata or command entry points. In a new shell, return to the checkout and
activate the same environment. Choose [extras](#add-dependencies-as-needed)
for the study or tests you plan to run.

## Install a wheel in a separate project

If you already have a checked wheel, start in a clean directory containing
that single wheel and run the second block. To build one yourself, start in
an activated checkout. This example creates a temporary project.

```bash
work=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$work" .
cd "$work"
```

Install the wheel in its own environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./qfe_infra-*.whl
python -m pip check
qfe demo --output-dir runs
```

The wheel includes the Python implementation, demo bars, SQL migrations, Julia
sources and project manifest, the Lab skill, the license and the notice. The
`examples/` scripts, citation file and optional C++ build are available in the
checkout and source archive. Keep the wheel or its source revision alongside
your project's dependency records.

## Build a separate research project

The [policy study](../examples/policy_to_portfolio/README.md) is a complete
example of a user project. From the source root, copy its four files to a new
directory and install the package there. The study uses only public imports.
No editable installation or repository on `PYTHONPATH` is needed.

```bash
work=$(mktemp -d)
python3 -m pip wheel --no-deps --wheel-dir "$work" .
cp examples/policy_to_portfolio/{README.md,requirements.txt,run.py,verify.py} "$work"
cd "$work"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./qfe_infra-*.whl -r requirements.txt
python -m pip check
report=$(python -I run.py)
python -I -S verify.py "$report"
```

With an existing wheel and a copy of the example, start at the virtual
environment step. The `ml` and `econometrics` extras install dependencies.
They do not install example scripts. Try changing the survey model in your
copy. Preserve the information cutoff, the common price path and the
independent ledger check so that you can attribute differences to the forecast.

For a study of your own, start with [a custom strategy](extensions.md) or
[a macroeconomic model](economics.md). Use an [external AI client or a
local scripted mission](llm_agents.md#在自己的项目中试用) if appropriate.
Keep provider archives, fitted parameters and credentials in your own
environment. Follow the [project boundary](architecture.md#infrastructure-and-user-projects)
when deciding whether a reusable method belongs upstream.

## Evaluate a candidate

Check the [release notes](../CHANGELOG.md) and identify the revision under
review. For a supplied wheel, compare its `sha256sum` with the digest received
through a trusted channel before installation. Use the [wheel instructions](#install-a-wheel-in-a-separate-project)
or [install the exact revision](#install-a-specific-revision). Start with the
[ledger check](#verify-a-replay) and choose one follow-up.

| Use | Next check |
| --- | --- |
| Coursework | Change the order size in a [standalone strategy](extensions.md) and reconcile the cash balance by hand. |
| Research | Use the matching source archive to run the [six-account study](../README.md#six-account-study). Identify which decision changed when the forecast stayed fixed. |
| Engineering evaluation | Run the [Python API](../README.md#python-api) outside the checkout. Compare the fill timestamp and price with the CLI ledger. |

When [reporting feedback](../CONTRIBUTING.md#report-a-problem), include the
version, environment, the first step that differed from your expectations and
a synthetic reproduction. Keep confidential details out of public reports.

## Verify a replay

All installation paths provide `qfe demo` and `python -m qfe_infra demo`. Without
`--output-dir`, the demo prints metrics only. With it, inspect the printed
directory. Check these values independently against the [input](../examples/data/DEMO.csv).

| File | Expected result |
| --- | --- |
| `fills.csv` | One purchase of 100 DEMO shares at 103 |
| `summary.json` | `metrics.total_commission` is 1.30 and `metrics.final_equity` is 100798.70 |

The CLI also accepts a [directory of daily CSVs](backtesting.md#csv-data-and-date-ranges).
From the checkout, this uses the same ten bars as the bundled demo.

```bash
python -m qfe_infra --csv-dir examples/data --symbols DEMO \
    --strategy buyhold --output-dir outputs
```

To exercise the Python API outside the checkout, [implement a strategy](extensions.md)
and verify its two fills. For private inputs, choose [data paths and permissions](configuration.md).

## Add dependencies as needed

For [replication and model transfer](replication.md), install
`.[econometrics]` from the matching source tree for the Python controls.
The optional `specialists` extra adds QuantLib for dated claims, PyBLP
for demand estimation and CVXPY with Clarabel for constrained funding.
Each backend loads only on request. Julia has a separate
[environment](economics.md#ce1).

Use the [resource table](configuration.md#choose-resources-by-task) and the
individual study guide to select extras. For the [six-account study](../README.md#six-account-study),
run `python -m pip install "qfe-infra[research,ml,risk]"` for the
latest release or `python -m pip install -e ".[research,ml,risk]"`
from a checkout. The scripts are in the source tree.
To install the same extras for your own scripts from a directory with
one wheel, run the following in the active environment.

```bash
wheel=(./qfe_infra-*.whl)
python -m pip install "${wheel[0]}[research,ml,risk]"
```

- If Bash cannot find `qfe`, check `command -v python` and
  `python -m pip show qfe-infra` in the active environment. Try
  `python -m qfe_infra demo` with that interpreter.
- If a study reports a missing dependency, install its extra in the same
  environment and run `python -m pip check`. Julia, a database server and Linux
  isolation tools need [separate setup](configuration.md).
- If a script cannot find local inputs, check the working directory. Run the
  examples from the checkout root or pass absolute paths for private data.
- Before contributing, follow the [validation checklist](publishing.md#validation).
  The base installation covers the demo. The full suite has additional requirements.
