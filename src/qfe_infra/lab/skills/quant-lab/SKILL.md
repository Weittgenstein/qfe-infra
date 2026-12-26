---
name: quant-lab
description: Run, resume or verify the six synthetic factor trials in QFE Infra through its authorized lab.v1 tools. Discover public research methods or inspect the offline benchmark and its evidence.
---

For a method question, use `research_discover` only when the host offers
the public capabilities profile. Start with `view="search"` and keywords in
`term`, then inspect an id with `view="inspect"`. Request `view="evidence"`
for checks and a synthetic example. If authorized for a local CLI instead,
use `python -m qfe_infra.capabilities search "keywords"` and replace
`search "keywords"` with `inspect ID` or `evidence ID`. An empty search
can mean limited coverage. Check units, required inputs, assumptions and
alternatives before recommending a method. Discovery grants no study access.
Keep the benchmark tools below separate from discovery.

Use the quant_lab MCP server. Discover lab_declare, lab_show, lab_run and lab_replay.
If the host offers the local CLI instead, run `./lab --describe` and send one JSON
request on stdin to `./lab`. Only CLI requests include `version` ("lab.v1") and
`operation` (the tool name without "lab_"). Use a fresh request_id for each call
and a stable idempotency_key for each logical write. Reuse that key after a lost
response. Respect read-only access and stop on a denial or exhausted budget.

For a new benchmark declare this family with lab_declare.

```json
{"request_id":"plan1","idempotency_key":"family","dataset":"synthetic_42","hypothesis":"短期反转与中长期动量对未来收益排序的解释力不同","factors":["REV_5","MOM_20","MOM_252_21"],"horizons":[1,5],"embargo":2,"round_trip_bps":10}
```

Keep the returned experiment_id. For an existing ID start with lab_show.
Use lab_run with limit 2 for the first batch. Read lab_show after reconnecting,
then run only pending trials using a new key and no limit. Keep both expected
insufficient-history failures. The 180-session training block cannot provide
the 253 observations required for MOM_252_21. Leave the split and budget fixed.

When complete, use lab_replay with a separate key. Check all six matched flags
and reference IDs. Report the experiment ID, original and replay attempt IDs,
four successes, two failure reasons, any differences and the attempts used.
Only report those counts when the evidence agrees. Never interpret a successful
tool call as proof of completion. Keep the holdout sealed and do not use file
access, shell commands or other tools to bypass a denial.
