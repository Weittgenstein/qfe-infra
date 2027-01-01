# Working on QFE Infra

QFE Infra (Quantitative Finance & Economics Infrastructure) serves researchers
and AI agents. Follow [CONTRIBUTING.md](CONTRIBUTING.md) and
[GOVERNANCE.md](GOVERNANCE.md). Use the contributor's preferred language
in conversation and professional English for public contributions.

## Start or resume a task

1. Run `git status -sb` and `git log -5 --oneline`. Preserve existing work.
   Use `git remote` to list names. Keep remote URLs and environment
   variables out of logs. Confirm the target before planning a push.
2. Read the [README](README.md), [architecture](docs/architecture.md) and
   [roadmap](docs/roadmap.md). Check the relevant code, tests and subject
   guides against the current revision. A fresh clone needs the
   [development setup](README.md#contributing). Reuse a suitable environment
   if one exists. Commands below assume its Python is active.
3. Work within the contributor's request. For “continue”, recover the last
   authorized task from the conversation, issue, branch and local changes.
   If the task is complete or ambiguous, report the state and ask what to
   do next. Discussion and review alone do not authorize edits. Roadmap
   entries never grant permission to start a cycle or release.
4. On a large contribution, coordinate shared interfaces and independent
   acceptance checks [in the issue](CONTRIBUTING.md#plan-a-larger-contribution).
   Choose methods and organize the work within that scope. Record progress
   there or in the PR. The maintainer coordinates the project roadmap.

## Design and research standards

- Keep [reusable mechanisms and user studies](docs/architecture.md#reference-models-and-research-projects)
  separate. Supply executable models, reference calibrations and independent
  checks. Version published estimates separately with a sample cutoff.
  Users control data, computing resources, fitted state, strategies and
  accounts. Keep industry assumptions and synthetic worlds in examples
  using public APIs. Research code must never read private simulator state.
- Aim for [textbook clarity and research-grade rigor](docs/cycle_six.md).
  Explain the assumptions, algorithm and failure cases. Keep the hard cases.
  Use [maintained libraries](docs/architecture.md#library-reuse) through
  public interfaces. Separate models, asset types and simulation frequencies.
- Preserve a standalone Python path, CLI, shell scripts and offline reports.
  Keep graphical, web and interactive menu interfaces out of scope. Follow
  the [language boundaries](docs/architecture.md#languages-and-dependencies)
  for Julia economics solvers and benchmarked C++20 components.
- Use `qfe_infra` imports and `qfe` or `python -m qfe_infra` in new examples.
  Keep implementation and resources in `src/qfe_infra/`. Preserve the
  [legacy import and CLI aliases](docs/publishing.md#project-identity) in
  `src/quant_engine/`, type identity, saved results and public protocols.
- State units, timing, information sets and extra assumptions at model
  boundaries. Verify pricing, forecasts and decisions separately. Preserve
  mature labels, rolling out-of-sample evaluation and the default close
  signal / subsequent open fill convention. Test that later revisions
  leave earlier decisions intact. Reconcile fills, positions, cash and equity.

## Verify and hand off

- Run focused tests first, for example `python -m pytest -q tests/test_backtest.py`
  for bar execution changes. Add regression coverage and exercise a
  plausible failure. Compare key results with an independent formula,
  implementation, reference program or ledger. Record versions, tolerances
  and observed errors. Separate synthetic, offline historical and live evidence.
- Follow the [CI and validation guide](docs/publishing.md#automated-verification).
  The full command is `python -m pytest -q`. PostgreSQL tests require an
  [isolated disposable database](docs/datasets.md#tests-and-current-limitations)
  named `quant_test_*`. Never use a research database. Report skips explicitly.
- Update affected guides and link to the original evidence. Start with
  [workflows](docs/workflows.md), the [model index](docs/models.md),
  [research evidence](docs/research_evidence.md) and [validation](docs/validation.md).
  For an authorized version change, align package and replay metadata with
  [CITATION.cff](CITATION.cff).
- Use a topic branch and PR into `main`. Check `git diff --check`, stage only
  intended files, inspect the staged diff and run `git diff --cached --check`.
  Keep credentials, private inputs, market data, filings, database backups,
  model weights and generated reports out of Git and public messages.
- Respect the contributor's instructions for local commits. Leave
  [DCO sign-off](CONTRIBUTING.md#sign-your-contributions) and the two
  [PR attestations](.github/pull_request_template.md) to the human author.
  Disclose material AI assistance and distinguish human checks from agent
  checks. Obtain permission before posting, pushing or changing remote state.
  Report changes, decisions, checks, gaps and any local commit IDs.

## Work on LLM agents

Distinguish [economic agents and LLM agents](docs/architecture.md#agents-and-llm-agents).
Use shared domain tools across external clients and QFE Agent Harness (QAH).
Follow the [engineering baseline](docs/llm_agents.md#技术基准与复用边界)
and [client identifiers](docs/llm_agents.md#client-identifiers). Check
current official sources and tested versions. Preserve historical protocols.
Keep base workflows usable without an LLM. Test information timing, recovery,
permissions, cost and reproducibility from the first tool.

Confirm authorization before using external inference or sending data.
Research, holdout evaluation and paper orders require separate grants.
Never relax constraints or bypass independent risk checks. Live deployment
requires a separate explicit decision.
