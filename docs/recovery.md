# Recover a local study after a lost worker

An analyst computes a value, writes a citation, then loses the worker before
saving progress. Recomputing the same number with a new receipt timestamp
would produce a different citation. A complete replay in a clean directory
cannot detect this failure. The [local study API](../src/qfe_infra/study_recovery.py)
retains the prepared record until it can confirm the exact source in the
[evidence archive](evidence_memory.md).

## Run a two-step example

Install the tools extra and use a private local filesystem on Linux.
The [example](../examples/study_recovery.py) discounts two synthetic annual
USD cash flows and checks the result with a separate direct sum. Run from the
checkout or copy the script beside an installation of the same version.

```sh
root=$(mktemp -d)
python examples/study_recovery.py "$root" --steps 1
# Substitute the mission_id printed by the first invocation.
python examples/study_recovery.py "$root" --resume "$mission_id"
```

The first process should report one attempt and one confirmed valuation.
The second should retain that receipt, add a control and finish with two
attempts. Repeating the last command rechecks the saved references without
running the calculations. The private mission directory holds both SQLite
databases. The exported summary and trace are derived views. Neither includes
the raw source bytes.

## What survives an interruption?

A [mission checkpoint](../src/qfe_infra/mission_store.py) and its event commit
atomically. A separate citation transaction may finish before the next
checkpoint. Reconcile the gap by content, under a single mission writer.

| Last durable event | Restart rule |
| --- | --- |
| Creation | Check grants, code, study identity and budget before computing. |
| Intent | The attempt is charged. Stop with `unknown_effect` unless the host explicitly marked the calculation pure and repeatable. Every new attempt consumes budget. |
| Prepared | Validate the exact record, receipt time and bytes. Reconcile a committed citation or publish those bytes once if authorized. No new calculation is needed. |
| Receipt | Verify the archived bytes and metadata, then continue with the next source id. |
| Terminal | Recheck confirmed sources and regenerate the summary and trace. |

The invariant is that each completed step has one verifiable reference and
the number of charged attempts never decreases. A prepared record can still
be confirmed after cancellation or expiry. Fresh publication requires a
valid grant inside the cancellation guard. A conflicting payload or changed
metadata at the same revision raises an error. Investigate the conflict
before continuing. Never repair a mismatch by deleting the archive.

## Adapting a project

* Define an ordered tuple of unique source ids and a digest over project
  code, inputs, method, parameters and hypotheses. QFE also checks its package
  digest and recorded runtime versions. The project must pin any additional
  libraries and bind the actual callback to its specification.
* Call `create` and `resume` from trusted host code with `permissions=("research",)`.
  The host callback receives the mission id and step id and returns a
  [Record](../src/qfe_infra/evidence_memory.py) and up to 1 MiB of source
  bytes. Keep large inputs in a separately verified archive. Use the
  receipt clock of the computed evidence and retain the underlying data
  vintage in the study specification.
* Use `repeatable=True` only when retrying every calculation is safe.
  Charging occurs before computation, so a crash just before execution can
  consume an attempt. A callback exception propagates. Interruption inside
  the callback cannot establish whether an external service acted.
* Call `MissionStore(root, mission_id).cancel()` for local cancellation.
  Duration includes offline time. Deadlines are checked at operation boundaries.
  Hosts must separately constrain a long-running or untrusted process. The
  study API confers no holdout, inference, execution or trading permission.

[Process death tests](../tests/test_study_recovery.py) force exit before and
after the prepared checkpoint and citation write. They verify exact recovery,
conflicts, expiry and attempt caps against the actual stored rows. The
[QAH tests](../tests/test_missions.py) separately exercise interrupted tool
dispatch. These checks cover host-controlled local storage. They provide no
general exactly-once guarantee for external effects.
