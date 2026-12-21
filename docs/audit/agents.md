# Research agents and supervised decisions

[S8 findings and decisions](../model_audit.md) · [Methods and examples](../models/agents.md)

Use an entire mission as the unit of success. Count correct proposals, valid refusals,
rejected proposals and completed effects separately. The host can protect an account
even when the planner makes every decision incorrectly. Historical scores below
refer to the specific tasks, prompts and local weights in the linked records.

## Access and state

### Tool access and external clients

**Validate** the LLM1–2 [Lab](../../src/qfe_infra/lab/service.py) at the client
boundary. The [SDK tests](../../tests/test_lab_mcp.py) exercise reconnect and
denial. The [native query](../validation.md#antigravity-cli) used an explicitly
supplied server under the earlier name. S7 verified new names offline. In a
separately authorized native exercise, distinguish automatic discovery, explicit
routing, model selection, a denied call and a retried experiment. Compare tool
receipts with the journal. Test file access independently of MCP permissions.
The remaining native checks and hosted adapters are deferred.

### Budgets, interruptions and events

**Retain** the LLM3/5/8 [worker](../../src/qfe_infra/qah.py) and
[release classifier](../../src/qfe_infra/wake.py). Receipt recovery and clock
checks address different failure modes. [Synthetic replay](../../tests/test_wake.py)
can check duplication, corrections and expiry on a single host. To qualify a
new worker, stop it after each intent, receipt and external effect, then replay
the same notice. Require one charge and one effect or an explicit unresolved
state. Remote billing and multi-host failover remain unmeasured.

### Evidence retrieval and authorization

**Validate** LLM4/13 retrieval beyond the six required items recovered in
[one comparison](../evidence_memory.md). A byte budget limits
[context](../../src/qfe_infra/research_memory.py). A dated grant limits
[shared sources](../../src/qfe_infra/evidence_memory.py).
[Expiry and revision checks](../../tests/test_evidence_memory.py) protect
lineage. Add unrelated archives at increasing sizes and vary context size.
Measure recall of contradicting evidence, stale citations, latency and cost
on unseen tasks, including a withdrawn source with a surviving old summary.

## Research decisions

### Preregistration and independent scoring

**Retain** the LLM6/7 [frozen protocol](../../src/qfe_infra/research_mission.py)
and [separate evaluator](../../src/qfe_infra/agent_evaluation.py). In the
[recorded comparison](../llm_agents.md#llm7) 28 model runs replayed trials
and failed conclusion checks. [Tests](../../tests/test_agent_evaluation.py)
keep failure costs. The joint null must be invariant to independent sign
changes of the block vectors.
Challenge the verdict rule with serially dependent nulls and independent task
families. Report false discoveries and inconclusive calls per family. Repeated
greedy completions share evidence.

### Turning sources into hypotheses

**Reference only** for LLM14 general literature reasoning. The
[protocol](../../src/qfe_infra/literature.py) uses two prepared sources and
bounded choices. [Tests](../../tests/test_literature.py) tie the declared
inputs to citations. The [second summary version](../llm_agents.md#llm14)
changed one model's score from 3/10 to 6/10 without an accepted proposal.
Freeze source vintages and score support for claims on unseen documents with
conflicting results. Include cases where neither source warrants registration.
Measure rejection of unsupported claims before any trial.

### Generated factors and replication

**Validate** LLM15/16 beyond short arithmetic tasks and the synthetic
[discovery family](../../src/qfe_infra/agent_discovery.py). Compare
[code repair](../../src/qfe_infra/research_code.py), prefix validity and
independent replication separately. [Tests](../../tests/test_agent_discovery.py)
exercise insufficient data. The [72 trials](../llm_agents.md#llm16) include
six training failures. Keep failures in the denominator. Freeze a larger
grammar, count distinct proposals after deduplication and score false
acceptances on new null samples at fixed total cost. Preserve process isolation.

### Review and team decisions

**Validate** independent review across authors. LLM9/17
[handoffs](../../src/qfe_infra/coordination.py) and the
[team experiment](../../src/qfe_infra/research_team.py) separate observations.
[Role and receipt tests](../../tests/test_research_team.py) check that separation.
[Matched scores](../llm_agents.md#llm17) of 5/12 and 2/12 for the two models
in both layouts leave little information about reviewer independence. Cross
model identities and permute evidence at equal cost. Count corrected errors
and new errors on the same cases, clustering repetitions by task.

## Investment decisions

### Constrained allocation and recovery

**Retain** the LLM10–12 split between [intent](../../src/qfe_infra/portfolio_mission.py),
independent sizing and [paper settlement](../../src/qfe_infra/paper_mission.py).
[Matched controls](../../tests/test_allocation_benchmark.py) distinguish
recovery from rejected plans. Neither local model passed any of the six
dynamic tasks in the [recorded comparison](../llm_agents.md#llm12).
Keep the original exposures after a veto in the loss calculation.
Test the same proposed trades against binding and slack constraints, and
report unsafe proposals separately from unauthorized fills.

### Annual mandates

**Reference only** for general portfolio management. LLM18's
[rule](../../src/qfe_infra/paper_management.py#L122) prescribes a 10% target
at drawdowns of at least 500 bp and 25% otherwise. The [independent audit](../../src/qfe_infra/mandate_audit.py)
and [handover tests](../../tests/test_mandate_study.py) check accounting and
authority. Both models missed all 51 triggers on [two historical windows](../paper_management.md).
The second window was exploratory. Predeclare independent episodes, vary
the trigger and measure missed defenses, unnecessary sales and simulated costs.
Keep inherited holdings separate from expired grants.

For issuer decisions see [LLM19](issuers.md#bounded-fundamental-analysis).
For matched proposals on a dated brief see [LLM20–22](integration.md#can-a-second-analyst-reproduce-a-decision).
