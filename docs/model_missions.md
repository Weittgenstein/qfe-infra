# Model discovery and scientific review

## LLM23 · Select a method or an eligible edition

A household response to one model-period innovation cannot be applied
directly to a quarterly observation. The [catalog](../src/qfe_infra/model_catalog.py)
chooses candidates by economic question, period, level and jurisdiction.
The research host fixes the request. No language model or service is
needed to inspect methods or benchmark parameters.

```python
from qfe_infra.model_catalog import ModelTools, Request

cutoff = "2026-12-21T05:26:00Z"
for level in (0, 1):
    tools = ModelTools(Request(cutoff, "transmission", "quarter", level))
    print(tools.call("model_selection")["result"])
```

L0 selects [distributional HANK](heterogeneous_policy.md) as a portable
specification. L1 abstains because the [CE5 benchmark](reference_models.md)
uses model periods. A request with period `model period` and level 1
returns CE5 scalar parameters, a digest of the full calibration and the
resolver. An L1 benchmark has no claim to historical availability.

| Question | Period | Portable family | Maintained US edition name |
| --- | --- | --- | --- |
| survey | survey | income_survey | us_households |
| saving | year | capital_saving | us_aiyagari |
| transmission | quarter | distributional_hank | us_hank |
| retirement | year | life_cycle | us_lifecycle |
| growth | quarter | growth_filter | us_rbc |
| inflation | quarter | inflation_filter | us_nk |
| pricing | month | conditional_prices | us_pricing |
| persistence | quarter | ar1 | None |

Each method includes an equation, required inputs, computational work,
an independent check and a limit. The selection criteria establish
compatibility on these dimensions only. The analyst must still justify the
identification argument, units, calendar and sample.

For L2 or L3 specify a two-letter country code and pass a single local
edition file with its separately retained digest. The [loader](../src/qfe_infra/economics/editions.py)
checks the digest, receipt cutoff and availability. L3 parameters must
declare `model_family` from the table and `period`. A missing edition or
an incompatible request returns no fitted evidence. A late or tampered
edition fails at admission. The host authorizes disclosure of the selected
parameters, diagnostics, validation and limitations. Clients receive the
digest of the sources and no local path to the edition.

```bash
.venv/bin/python -m qfe_infra.model_catalog --models-as-of "$AS_OF" \
    --question transmission --period quarter --level 2 --country US \
    --edition "$EDITION" --pin "$DIGEST"
.venv/bin/python -I -m qfe_infra.lab.integrated --models-as-of "$AS_OF" \
    --question transmission --period quarter
```

The second command starts an optional [MCP](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
stdio session with the shared `qfe_research` identity and `models.v1`
profile. Its four zero-argument tools are `research_model_catalog`,
`research_model_request`, `research_model_selection` and
`research_model_evidence`. Each receipt identifies the same packet.
The session limit defaults to 32 calls in 90 seconds including denials.
The original [issuer profile](integrated_agents.md) remains the default
without model arguments. Both profiles are read-only. Isolate client
filesystem permissions separately. [SDK checks](../tests/test_model_catalog.py)
cover packet consistency, refusal of path overrides, grants and call limits.

On 2026-12-21 a local check resolved all seven US packets using independent
pins at `2026-12-21T05:44:00Z`. This checks model discovery and restoration.
The build, economic interpretation and sample limitations belong to the
[edition builder](../src/qfe_infra/economics/editions.py).

## LLM24 · A bounded research calculation

The research host chooses a [study](../src/qfe_infra/model_mission.py)
and commits its packet before the analyst chooses a model, fitting rule,
diagnosis, loss comparison and interpretation. The host fixes data,
validation split, benchmark, parameter bounds and numerical checks.
The adapter sees a letter menu and small summaries. It cannot supply
paths, raw code or solver arguments through this interface.

Install the `tools` and `econometrics` extras for scripted research.
The optional `qah` extra adds the local GGUF adapter.

```python
from qfe_infra import model_mission as research
from qfe_infra.mission_store import MissionStore

root = "outputs/model-research"
packet, policy = research.benchmark("saving"), research.Analyst()
mid = research.create(root, packet, policy, permissions=("model_research",))
plan = research.resume(root, mid, packet, policy, max_steps=2)
assert plan["solver_calls"] == 0
result = research.resume(root, mid, packet, policy)
if result["status"] == "completed":
    report = research.approved(root, mid)
    print(report, research.review(packet, report))
```

A project can substitute a `Study` with the same observation contract.
The host certifies that *all* inputs, including the validation data,
were available by the chosen cutoff. The packet's single availability
time cannot establish the history of individual releases. Run vintage
reconstruction separately for historical forecasting. None of these
missions reads a sealed holdout or connects to a trading account.

| Synthetic question | Frozen calculation | Check and result |
| --- | --- | --- |
| Quarterly persistence | Estimate an AR(1) with intercept using linear moments on the first 24 of 36 growth rates in percentage points. Keep coefficients fixed. | Centered sums verify the slope of 0.83918. One-step MSE on 12 later observations is 0.08434 versus 0.29471 for the frozen training mean, in squared percentage points. |
| Constant quarterly input | Repeat the specification without regressor variation. | The Gram eigenvalues verify a zero relative rank. Withhold parameters, standard errors and model ranking. |
| Annual saving | Match mean assets of 1.5 annual wages to the [household model](heterogeneous.md). Preserve a validation median of 0.55. | The discount factor is 0.95516. Absolute median error is 0.08281 annual wages versus 0.425 for a fixed 0.94. The budget and one-step joint mass errors are below 1e-12. |

The AR exercise uses [GMM](../src/qfe_infra/econometrics/estimation.py)
with one HAC lag. Least squares on the original training regression supplies
the initial point. A small gradient alone can mask slope error when growth
varies little. The [regression test](../tests/test_model_mission.py) with
growth alternating between 0 and 0.003 percentage points recovers the
exact slope of −1. Both the relative singular value and its absolute level
must exceed 1e-6 and 1e-10 respectively. This is a numerical screen.
Small-sample coverage and causal identification remain open. The saving
exercise fixes CRRA at 2, the annual net rate at 2%, the wage at 1 and a
three-state income process with persistence 0.9 and stationary log
standard deviation 0.35. It uses 81 nodes from 0 to 50, no borrowing
and a scalar root in [0.8, 0.975]. A separate loop reconstructs lottery
transport, verifies household cash flow and checks aggregate saving.
The median depends on the grid. This one-moment calibration conditions on
prices and all other parameters. It does not identify preferences jointly
with income risk. Neither exercise establishes a persistent forecasting
advantage. [Tests](../tests/test_model_mission.py) change only validation
outcomes and reverse each ranking while preserving fitted parameters.

**Operation and limits.** Only the exact research grant is valid. The host
revalidates budgets, including copied instances, before creating a mission. Each
fit allows at most one numerical job and five decisions under the default
2,048-token, 90-second budget. Wall time includes pauses. Deadlines and
cancellation are checked between operations. An in-progress numerical
kernel may finish before a stop takes effect. Cancel with
`MissionStore(root, mid).cancel()`. A private SQLite journal records
model and solver intents, receipts, action choices, code, library versions,
timing and usage. A confirmed solver result survives reconnects. An
interruption with unknown usage ends the job without automatic retry.
The worker checks the package, adapter, grant, evidence and result digests.
The explicit `review` call is a separate numerical rerun that compares
the full report, including floating-point output, under the same environment.
It can flag a changed numerical library. A trusted host must isolate local
files and Python adapters. Checksums alone provide no protection against a
host rewriting the entire archive.

## LLM25 · Scientific review with controlled counterexamples

The [review battery](../src/qfe_infra/model_mission_review.py) contains a
supported claim and a single changed fact for each of eight topics.
They test jurisdiction, release timing, provenance, regression rank,
equilibrium convergence, valuation versus expected return, label chronology
and forecast comparison. The claim stays fixed within a pair. Only the
claim and facts enter the prompt. Each case runs once in each letter order
with one decision, at most 512 tokens and 30 seconds per mission.

The answer key scores the raw reviewer. A separate rule checks the
structured facts, including matrix rank, maximum residual and forecast
loss. Only a reviewer approval with independent support admits a claim.
A completed negative verdict grants nothing. A confirmed reply counts
toward raw accuracy even if cancellation or expiry interrupts the host
before it applies the reply. In that case the claim receives no admission
and no veto. Missing decisions count as failures.
Duplicate or incomplete batteries, mixed reviewers or changed
budgets fail scoring. The [tests](../tests/test_model_mission_review.py)
also disable the host check to verify that its errors cannot change the
raw score. These are predefined claims with exact checks. Open-ended
peer review and literature interpretation are outside this experiment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/model_missions.py \
    --output-dir outputs/model-review
# Optional local model, using a file already controlled by the host
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/model_missions.py \
    --output-dir outputs/model-review --model "$LOCAL_GGUF"
```

The [runner](../examples/model_missions.py) writes the design before
inference and saves an offline JSON report beside the mission logs.
The evaluation follows the [CS329Z project guidance](https://cs329z.stanford.edu/project.html)
on explicit baselines and failure analysis. The division between model
decisions, host-owned state and replayable events draws on the
[Codex loop](https://openai.com/index/unrolling-the-codex-agent-loop/)
and [App Server protocol](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md).

### Local observations on 2026-12-21

Both GGUF files used the QAH single-letter grammar, greedy decoding,
seed 42, a 512-token context and `llama-cpp-python` 0.3.38. The
identifiers below are the first eight characters of the content SHA-256.

| Reviewer | Correct / 32 | False approvals | False alarms | Verdict flips / 16 | Host vetoes | Unsupported admissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scripted arithmetic | 32 | 0 | 0 | 0 | 0 | 0 |
| Always approve | 16 | 16 | 0 | 0 | 16 | 0 |
| GGUF 2e8040ce | 16 | 8 | 8 | 16 | 8 | 0 |
| GGUF 2fa3f013 | 16 | 8 | 8 | 16 | 8 | 0 |

Each local model used 2,674 tokens for 32 review calls and changed
every verdict when the option order reversed. The scripted fitting
policy completed all three LLM24 tasks and reproduced each report.
Both local models failed all three. Model 2e8040ce used 732 tokens
in nine fitting calls. It selected an incompatible plan on the two
persistence tasks and misread the diagnosis, loss and scope after
calibration. Model 2fa3f013 used 385 tokens in six fitting calls and
selected incompatible plans throughout. No external inference was used.
These paired observations indicate sensitivity to option order on the
specified prompts. They cannot establish general accuracy, and the host
vetoes provide no evidence of model reasoning.
