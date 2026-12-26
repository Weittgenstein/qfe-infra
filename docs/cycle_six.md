# Cycle six · Agent-oriented economic research architecture

[Order and current milestone](roadmap.md#execution-sequence) ·
[Ownership](architecture.md#infrastructure-and-user-projects) ·
[Evidence](validation.md)

## What qualifies as an improvement?

Aim for **textbook-quality clarity and rigor** while preserving and improving
**research-grade capabilities**. Retain the economic mechanisms, hard numerical
cases, realistic timing, uncertainty and operational failure modes. A smaller
analytic control can test a full model. It cannot replace that model. Require
a derivation or system invariant, an intelligible algorithm, evidence independent
of the production path and an example that breaks a plausible shortcut.
Reject simplifications that silently narrow the domain, reduce precision,
discard diagnostics or bypass professional engineering constraints.

Assume an agent can already implement an algorithm correctly. Compare a proposed
component with a sound local implementation or specialist library. Identify
the incremental benefit in economic meaning, validation, calibration, speed,
maintenance or cost of replication, and a use case where the alternative wins.
Preserve the ordinary Python path, legacy imports, command and tool protocols,
model archives and native interfaces. Use external libraries through their
public contracts. A research project owns its data, identification argument,
parameters, investment mandate and institutional mapping.

The following are acceptance criteria. Passing a software check does not
establish that a human or agent has learned to use the method. Keep synthetic,
offline historical and live evidence distinct. Never train against private
assessment answers. Change the single next milestone after verified increments.

## 1. Engineering and research reliability

**S10 · Architecture and teachability audit.** Extend the [model audit](model_audit.md)
and [dependency review](library_review.md) through cycle five. Map every
implementation area, public entry, optional language boundary, state owner
and direction of dependency. Identify cycles, private cross-layer access,
duplicate rules, accidental wrappers and tests that repeat the implementation.
Freeze behavioral and cost baselines before targeted refactoring. Record each
material decision, residual debt and why independent computations remain
separate. Review representative theory-to-code paths for unwarranted shortcuts.
Preserve old computations and verify equivalence or document a corrected defect.

**Phase 52 · Research claims.** Tie selected rows, actual controls, covariance,
vintages, units, targets, realized values, diagnostics and cutoffs to a portable
record. Derive report facts and save incomplete work explicitly. Detect
changed filters, fabricated checks, late inputs and exaggerated precision.
Separate numerical agreement from inference, interpretation and authorization.

**Phase 53 · Decision clocks.** Audit the observations behind size, submission,
execution, receipt and settlement for daily, book and hedge examples. Vary
future prices and revisions without changing prior intent. Reject same-fill
sizing, premature daily volume and immature labels. Keep queue ambiguity and
conditional execution visible even if a ledger balances.

## 2. Discovery and composition

**Phase 54 · Capabilities.** Map stable public methods for both HANK families,
household surveys and saving, panel IV and GMM, EWMA and GARCH, options,
corporate cash flows and valuation, portfolio execution, accounts and evidence.
Describe assumptions, inputs, units, dependencies, limits, examples and checks.
Allow several or no candidates. Distinguish L0 specifications, L1 benchmarks,
L2 dated references and L3 user studies from empirical maturity. Preserve old
selection behavior. Resolve documented entries on installed builds.

**LLM26 · Progressive discovery.** Share overview, search, inspection and
evidence across Python, CLI, MCP, the lab skill and QAH. Bound response size,
expose missing inputs, runtimes and grants, and check false refusals and real
restrictions. Keep old clients usable. Measure calls and response sizes offline.

**Phase 55 · Economic relationships.** Extend dated quantity contracts with
conditional relationships between questions, mechanisms, methods, variables
and evidence. Exercise three cross-field paths with valid links, explicit
assumptions and forbidden substitutions. Test model periods, rate definitions,
P versus Q, cash versus earnings and value versus return. Require no graph
service or common solver superclass.

## 3. Scientific controls

**CE27 · Policy experiments.** Specify shock shape, rate convention, horizon,
target period and tolerance. Invert a nonlinear equilibrium on a stated
branch and recompute the realized response. Diagnose ambiguity, infeasibility
and convergence. Compare linear and nonlinear responses across grids and
horizons. Reconcile group consumption, distinguishing initial cohorts from
contemporaneous ranks. Retain CE5 portfolio choice and CE24 distribution dynamics.

**Phase 56 · Independent checks.** Exercise volatility, two-way IV covariance,
option prices and sensitivities, portfolio constraints, household transmission,
corporate cash flows, trading accounts and integrated studies. Record reference,
units, tolerance, shared engines and limits. For each area require a meaningful
negative control and an independent formula, implementation or identity.

**LLM27 · Research design.** Check an estimand, minimum defensible design,
identification, alternatives, escalation trigger, additional inputs, falsifier
and stopping rule. Accept a specialist tool, a simpler analysis or abstention.
Keep a defensible plan distinct from an identified effect.

**CE28 · Calibration transfer.** Track measured, estimated, inherited, assumed
and equilibrium parameters. Transfer a US reference to a synthetic alternative
institution. Distinguish holding parameters fixed from renewed clearing.
Test wave-local identities, interactions, reverse order, joint differences
and small exhaustive decompositions. Report path sensitivity without a causal claim.

## 4. Continuity and accounting

**LLM28 · Durable missions.** Inject interruptions before and after computation,
evidence writes and checkpointing. Reopen in another process. Reuse confirmed
receipts, refuse conflicts, preserve attempts and expiry, and stop for unknown
effects. Keep research, holdout and simulated orders separately authorized.

**Phase 57 · Conditional account extension.** First compare two independent
settlement conventions. Extend only the common invariant if it can coexist
with legacy accounts. Separate entitlement, pending obligations, spendable cash,
flows, fees and dated currency translation. Exercise late, duplicate and corrected
postings. Reconcile unchanged value on pure settlement at fixed marks. Keep tax
eligibility, statement formats and calendars local. Defer incompatible work
with an explicit counterexample.

## 5. Transfer and evaluation

**Phase 58 · Final review.** Run full regression with disposable PostgreSQL,
Julia and native checks, supported Python installations and upgrade from 0.3.0.
Exercise an installed structural study, inference, execution, cross-model research
and a user extension outside the checkout. Reproduce the flagship and perturb
an assumption without overwriting its baseline. Revisit S10 findings and costs.

Trace ten paths through architecture, event systems, numerical methods,
econometrics, pricing, computational economics, corporate finance and IO,
investment and execution, agent engineering and integrated research.
Each needs a question, theory or invariant, algorithm, source, working example,
independent check, failure and extension exercise. Distinguish exemplary,
conditional and critical readings. Prove that professional constraints survive
the changes. Do not count reader proficiency as a software test.

**LLM29 · Evaluation.** Run deterministic discovery, semantics, evidence, timing,
numerical, recovery, accounting and installation cases. Separately freeze fresh
blinded tasks, resource limits and analysis for future authorized client trials.
Compare 0.3.0, candidate, alternatives and balanced method information.
Track reliability, cost, errors, voluntary reuse, justified refusal and retained
work when assumptions change. Preserve historical scores, caps and failures.
Report null and adverse outcomes. External calls and publication require
separate decisions.

## Implementation record

* [S10](engineering_review.md)
* [Phase 52](claims.md)
* [Phase 53](decision_audit.md)
* [Phase 54](capabilities.md)
* [LLM26](capabilities.md)
* [Phase 55](relationships.md)
* [CE27](policy_experiment.md)
* [Phase 56](verification.md)
* [LLM27](research_design.md)
* [CE28](calibration_transfer.md)
* [LLM28](recovery.md)
* [Phase 57](settlement.md)
* [Phase 58](cycle_six_review.md)
* [LLM29](agent_research_review.md)
