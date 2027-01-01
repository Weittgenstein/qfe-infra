# Contributing to QFE Infra

| Goal | Where to start |
| --- | --- |
| Reproduce a result or challenge an assumption | [Report a problem](#report-a-problem) or review the relevant issue or PR. No fork is needed. |
| Contribute code, proofs, tests or documentation | [Plan larger changes](#plan-a-larger-contribution) or [work from a fork](#work-from-a-fork) for a small correction. |
| Work with an AI assistant | [First-session prompt](#first-session-with-an-ai-assistant) and [repository instructions](AGENTS.md) |
| Investigate a particular market, firm or strategy | [Use the package in your own project](docs/getting_started.md#build-a-separate-research-project). Keep your data, estimates and account there. |

Read [how decisions are made](GOVERNANCE.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Anyone can review a derivation,
test a claim or suggest a different approach.

## Report a problem

Include the revision or wheel version, Python and OS versions, relevant
dependencies, a small synthetic input, the command, and expected and observed
results. For a model discrepancy, state the data available at decision time,
units, benchmark and tolerance. Use the [security policy](SECURITY.md) for
sensitive reports.

Keep real prices, filings, API responses, account records, model weights,
private prompts and credentials out of issues, logs, patches and tests.
Check rights to any third-party material. Cite references and identify
copied or adapted code with its license and any required notices.

## Plan a larger contribution

You can lead an entire research or engineering effort. Check the
[architecture](docs/architecture.md) and [existing work](docs/roadmap.md)
first. For a new model, a change to execution semantics or a breaking API
change, discuss the proposed behavior and independent check in an
[issue](https://github.com/Weittgenstein/qfe-infra/issues/new/choose)
before implementation. Small corrections can go straight to a PR.

Use a [model proposal](.github/ISSUE_TEMPLATE/model_proposal.md) for a method
or simulation rule, or an [engineering proposal](.github/ISSUE_TEMPLATE/engineering_proposal.md)
for work such as formal verification, agent evaluation or data processing.
One issue can cover several related PRs.

1. **Define the boundary.** Give a concrete use case and explain what can
   be reused in another study. Compare existing components and maintained
   libraries. Identify the data and assumptions each user must supply.
2. **Coordinate shared decisions.** Agree with the maintainer and affected
   contributors on public inputs, outputs, failure behavior, compatibility
   and acceptance evidence. Choose your own tools and research methods.
   Revisit the issue if a shared contract or dependency needs to change.
3. **Make the work reviewable.** Link each PR to the issue. State what it
   establishes, how to falsify the claim, and which questions remain.
   Record dependencies between PRs and keep each merge usable on its own.
   A domain reviewer can post independent results without write access.

For example, an order lifecycle verification project could first specify
how partial fills and cancellation affect remaining quantity. A second PR
could prove an invariant for those transitions. A third could replay the
same traces against the engine and test a deliberately invalid transition.
State exactly which engine behavior the proof covers and where the mapping
from code to specification still relies on review.

## Propose a model

Open a model proposal issue with the question, references, assumptions,
input timing and units, and the smallest independent calculation that could
disprove the implementation. Identify the reusable interface and the
parameters or fitted state that stay in a [user project](docs/architecture.md#infrastructure-and-user-projects).

For example, consider a proposed order arrival model with a baseline rate
of 2 events per second. Each arrival adds 0.5 events per second to the rate,
with a one-second half-life. After one observed arrival at second 1, the
rate at second 2 should be 2.25 events per second. Check it to an absolute
tolerance of `1e-12` in those units. Appending an arrival at second 3 must
leave the earlier result unchanged. This synthetic check tests timing and
decay. Claims about actual order flow need a separate empirical test.

For a new model family, update the [model index](docs/models.md) and link
the [evidence](docs/research_evidence.md) to its data, tests and limitations.

## AI-assisted contributions

AI assistants can help throughout a project, including design, implementation,
experiments and review. You are responsible for the contribution. Check
generated code, proofs, references and numerical claims yourself. Describe
material assistance and what you verified in the pull request. Keep private
inputs out of prompts sent to external services. Only the human author can
make their [DCO certification](#sign-your-contributions).

### First session with an AI assistant

Open your checkout in your preferred client. Replace the bracketed text
with your own question, issue or proposed change. You can start with a
research question even if you have not chosen a method.

```text
I am contributing to QFE Infra. My goal is [question or issue].
Read AGENTS.md and CONTRIBUTING.md. Start with a read-only review.
Check this branch, local changes, remote names and relevant tool versions.
Keep remote URLs, environment variables and private inputs out of logs.
Trace the relevant public interfaces, implementation, tests and evidence.
What can I reuse? What belongs in a separate study? What is uncertain?
Suggest an approach, alternatives, an independent check and a way to
review the work in stages. Flag decisions to discuss with maintainers.
Wait for my scope and permissions before installing, editing, running
experiments, calling external services or posting anything.
```

For implementation, specify the agreed scope, resources, tests and whether
the assistant may make local commits. Keep personal preferences outside
tracked files. A local `AGENTS.override.md` in this checkout is ignored by
Git. If your client loads it in place of `AGENTS.md`, instruct it to read
the shared file as well.

## Work from a fork

[Fork QFE Infra](https://github.com/Weittgenstein/qfe-infra/fork) on GitHub.
The fork is public. Clone it with complete history. In Bash, replace
`YOUR_LOGIN` with the owner of your fork and choose a descriptive branch name.

```bash
git clone https://github.com/YOUR_LOGIN/qfe-infra.git
cd qfe-infra
git remote add upstream https://github.com/Weittgenstein/qfe-infra.git
git fetch upstream
git switch --no-track -c topic/next-open upstream/main
git status -sb
```

Here `origin` is your fork and `upstream` is the project. For an existing
clone, list names with `git remote` before adding a remote and verify the
destinations privately. Start each new topic from the
current upstream target. A maintainer working in a direct clone uses
`origin/main` as the base and also opens a PR.

## Develop and verify

1. Follow the [editable installation and initial tests](README.md#contributing).
   Install any [additional dependencies](docs/configuration.md#choose-resources-by-task)
   your change needs. The examples assume an active virtual environment.
2. Add a focused test or a reproducible documentation example. Compare
   model results with an independent formula, reference implementation or
   ledger. Preserve timing, units and the distinction between forecasts,
   pricing and investment decisions. Label synthetic and historical results.
3. Run the relevant tests. For a change to the installed interface, run
   `qfe demo` and [check its ledger](docs/getting_started.md#verify-a-replay).
   For changes that affect users, update the [release notes](CHANGELOG.md)
   with compatibility or migration details where applicable. Follow the
   [full validation guide](docs/publishing.md#validation) for wider changes.
   Database tests require a disposable `quant_test_*` database.
4. Review the diff, [sign your commits](#sign-your-contributions) and
   [open a pull request](#open-a-pull-request) against `main`.

### Where a new test runs

Put offline checks in a top-level file such as `tests/test_order_flow.py`.
Use synthetic inputs. Run the file directly with
`python -m pytest -q tests/test_order_flow.py`. The
[core job](.github/workflows/core.yml) discovers new files automatically
and fails on skipped tests. It installs `.[econometrics,ml,test]` on
Linux with Python 3.12. The [distribution jobs](.github/workflows/verify.yml)
run their own selection.

Keep checks requiring additional software or services in a separate file.
If a module needs an exception, explain it in the PR, list the exact
module in the core workflow and give the command and evidence for running
it separately. An exclusion applies to every test in that file. Keep
portable checks in a file that runs in CI. For proof scripts or a new
source format, discuss the toolchain and
[source distribution inventory](docs/publishing.md#files-to-review)
with the maintainer.

## Sign your contributions

We accept contributions under [Apache-2.0](LICENSE). Section 5 covers
intentional submissions for inclusion. Read the
[Developer Certificate of Origin 1.1](https://developercertificate.org/)
before contributing. Check that you have the right to submit the work,
including any work done for an employer or university.

Each new commit in a pull request, including a merge commit on the branch,
requires its author's `Signed-off-by` trailer. If you can make the DCO
certification, check your Git author and committer identity and use
`git commit -s`. Your name and email address will be part of the public
history. Configure a suitable public address before committing. Sign only
for yourself. A sign-off records your certification. It does not transfer
copyright or cryptographically verify your identity.

For example, after editing the next-open test, review and sign your change
yourself. Substitute the paths and message for your contribution.

```bash
git diff --check
git add -- tests/test_backtest.py
git diff --cached
git diff --cached --check
git commit -s -m "Test the next-open execution rule"
```

If you use unsigned local checkpoints, review and sign each of your own
commits before sharing. Signing only the last commit leaves earlier ones
unsigned. For a private, linear branch containing only your own work,
you can use `git rebase --force-rebase --signoff upstream/main` after
reviewing all commits and confirming your author identity. This rewrites
history. Never use it to sign for someone else or rewrite a shared branch.

## Open a pull request

From the topic branch, fetch the current target and inspect the full range.
Use the checker from the trusted target, even if your PR edits the checker.

```bash
git fetch upstream
git log --oneline upstream/main..HEAD
git diff --check upstream/main...HEAD
checker=$(mktemp)
git show upstream/main:tools/check_dco.py > "$checker" &&
  python -I "$checker" upstream/main HEAD
```

Resolve any missing sign-offs before pushing. If `main` advanced, bring the
branch up to date. For a shared topic that has diverged, use
`git merge --no-commit upstream/main`, resolve conflicts, review the staged
diff and test the result before you run `git commit -s`. Check the range
again, including the merge commit.

Check `git branch --show-current` and confirm that `origin` is **your fork**.
Push the topic branch with `git push -u origin HEAD`.
On GitHub choose `Weittgenstein/qfe-infra:main` as the base and
`YOUR_LOGIN/qfe-infra:topic/next-open` as the head. Use the
[PR template](.github/pull_request_template.md). Include the commands,
results, skips, known limits and any effect on public interfaces or
previous studies. Credit sources and reviewers. Complete the two
attestations yourself after checking the diff and DCO.

Respond to review threads and CI failures on the same branch. The
maintainer reviews the changes and evidence before merging. Reviewers
should inspect workflow and dependency changes before approving a fork
run and use an isolated environment without credentials or private data
to execute contributed code.

## Review sign-offs

Use a complete local Git history and the checker from the trusted target
branch. Pass the actual target and contributor tips, for example
`python tools/check_dco.py main topic`. Use the contributor's branch tip
even when the hosting service also provides a temporary merge commit.
The check covers commits reachable from the second tip and absent from
the first. It leaves earlier history alone.

The final trailer block follows a blank line and contains one
`Key: value` per line. The sign-off must match the commit author's
original name and email. Exit code 0 means all commits match, 1 identifies
commits with missing or incorrect sign-offs, and 2 reports an empty or
unverifiable range. Ask the original author to correct missing sign-offs.
Review provenance and third-party notices separately before merging.
