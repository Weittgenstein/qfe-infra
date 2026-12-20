# LLM agents and decision checks

[Model index](../models.md) · [Workflows](../workflows.md#llm-agents-and-research) · [Permission boundaries](../configuration.md#control-external-access)

An economic **agent** chooses within a model. An **LLM agent** uses tools
under a host's permissions. The studies below grade different outcomes.
An accurate replay can preserve a wrong decision.

Start with the scripted controls. For local inference, supply a trusted GGUF
file and record its hash, prompt, decoding settings, budget and runtime.
The reported small-model runs used specific SmolLM2 files. Changing the
weights or the prompt creates a new comparison. The [evaluation protocol](../llm_agents.md#评估与运行边界)
separates task completion, evidence quality, costs and recovery.

## Tools, memory and recovery

### Tool access and external clients

[Lab](../../src/quant_engine/lab/service.py) exposes synthetic factor trials
under the intersection of mission and caller permissions.
[Profiles](../../src/quant_engine/lab/profiles.py) bind clients to a local
interpreter and workspace. Supply a separate root for each experiment.

**Synthetic.** [Lab tools](../../examples/lab_tools.py) expect four successes
and two short-history failures. [Replay tests](../../tests/test_lab_study.py)
check all six. [Client comparisons](../../examples/lab_clients.py) cover three
SDK configurations. [Codex App Server](../llm_agents.md#外部客户端) exercised
the six-trial workflow without inference. In a separate four-trial example,
[Antigravity CLI](../validation.md#antigravity-cli) read the plan through
`lab_show` without running a trial. This check measures tool access only.

### Budgets, interruptions and events

The [Quant Agent Harness](../../src/quant_engine/qah.py) tracks steps, calls,
trial attempts and usage. [Mission state](../../src/quant_engine/mission_store.py)
and [event delivery](../../src/quant_engine/wake.py) separate the host budget
from the simulated release clock. Preserve the journal, task ID and caller
identity. Uncertain side effects can stop recovery.

**Synthetic.** [Event missions](../../examples/event_missions.py) exercise
dated notices and corrections. [Recovery tests](../../tests/test_wake.py)
check delivery under retries. In the [local comparison](../llm_agents.md#llm8),
three runs finished after the visible budget changed. The task was reused
during debugging. These observations cannot identify a causal prompt effect.

### Evidence retrieval and authorization

[Working memory](../../src/quant_engine/research_memory.py) selects material
under a context budget. [Shared evidence](../../src/quant_engine/evidence_memory.py)
also needs a dated grant, source bytes and a visible revision. Check
withdrawals, citation identity and counterevidence before reuse.

**Synthetic.** Compare [context compression](../../examples/agent_memory.py)
with the separate [cross-task experiment](../../examples/evidence_memory.py).
Authorized sharing recovered all six required items including both adverse
items in the [controlled comparison](../evidence_memory.md#受控结果).
[Tests](../../tests/test_evidence_memory.py) challenge forged and out-of-scope
references. The reused development sample measures retrieval and computability.

## Claims and validation

### Preregistration and independent scoring

A [research mission](../../src/quant_engine/research_mission.py) freezes the
direction, primary factor and stopping rule. The host grades a verdict against
the declared family using block sign flips and multiplicity adjustment.
The inference depends on block exchangeability. Keep evaluation seeds separate
from development.

**Synthetic.** [Repeated evaluation](../../examples/evaluate_agents.py)
compares a script with different runtimes on two tasks. The deterministic
control passed four times. All 28 recorded [model runs](../llm_agents.md#llm7)
replayed the trials but failed the conclusion check.
[Evaluator tests](../../tests/test_agent_evaluation.py) distinguish these outcomes.
Repeated greedy runs are dependent.

### Turning sources into hypotheses

The [literature protocol](../../src/quant_engine/literature.py) checks five
choices against dated evidence and a fixed menu before registration.
A new study needs its own sources, publication times, admissible hypotheses
and scoring contract. Registration gives no permission to run a trial.

**Controlled evidence with synthetic study inputs.** [Literature example](../../examples/literature.py)
uses two source layouts. [Checks](../../tests/test_literature.py) bind the
declaration to its citations. The rule passed twice. The [two local models](../literature.md)
each made three correct choices out of ten and produced no accepted proposal.
The registered rule has no measured investment result.

### Generated factors and replication

[Generated expressions](../../src/quant_engine/research_code.py) require
[Linux isolation](../isolated.md), explicit authorization and a reference
calculation. [Discovery](../../src/quant_engine/agent_discovery.py) fixes trial
counts and checks proposals against new paths. Supply separate seeds and a
frozen family for any new evaluation.

**Synthetic.** Use the [repair](../../examples/research_code.py) and
[discovery](../../examples/agent_discovery.py) commands with their documented
flags. Both models failed both [repair tasks](../research_code.md#本地结果).
The [replication experiment](../agent_discovery.md#本地评测) recorded 12/12
correct initial judgments for the rule, 3/12 and 1/12 for the two models.
[Failure cases](../../tests/test_agent_discovery.py) retain insufficient history.

### Review and team decisions

[Paired review](../../src/quant_engine/coordination.py) reconstructs the
author's evidence before a second judgment. The [team study](../../src/quant_engine/research_team.py)
compares one worker with separate roles at equal budgets. Use the same cases
and preserve role-specific observations. Shared weights can correlate errors.

**Synthetic.** [Review missions](../../examples/review_missions.py) compare
self-review with an [independent review](../llm_agents.md#llm9).
In [research teams](../../examples/research_teams.py), final accuracy matched
between layouts for each adapter. The [rule scored 12/12](../research_teams.md#离线结果)
and the models 5/12 and 2/12. [Tests](../../tests/test_research_team.py)
check evidence and roles. The small comparison cannot establish general equivalence.

## Allocation and supervised paper accounts

### Constrained allocation and recovery

A model selects a [portfolio intent](../../src/quant_engine/portfolio_mission.py)
from a bounded menu. The host solves weights and checks target limits.
The [paper path](../../src/quant_engine/paper_mission.py) requires separate
account authority. Supply a private simulation root and a policy with explicit
limits. A rejected instruction can leave existing exposure unchanged.

**Synthetic.** [Matched benchmarks](../../examples/allocation_benchmark.py)
compare dynamic tasks and fixed observations. Both local models passed
zero of six complete dynamic tasks. [Recovery and decision scores](../llm_agents.md#llm12)
use different denominators. [Tests](../../tests/test_allocation_benchmark.py)
check matched inputs and preserve failed paths.

### Annual mandates

The [annual study](../../src/quant_engine/mandate_study.py) asks for 10%
exposure at a drawdown of at least 500 bp against a rolling peak and 25%
otherwise. The [independent audit](../../src/quant_engine/mandate_audit.py)
checks triggers, vetoes, fills and permission changes. Supply a separately
authorized local account and, for historical runs, a snapshot with actions.

**Synthetic and historical.** [Paper management](../../examples/paper_management.py)
includes an outage, revocation and handover. Across [two historical windows](../paper_management.md#第二段历史与独立复核),
the rule chose defense on 51/51 triggers. Both models scored 0/51 each.
[Tests](../../tests/test_mandate_study.py) exercise recovery. The second window
was a sensitivity check. All execution was simulated.
