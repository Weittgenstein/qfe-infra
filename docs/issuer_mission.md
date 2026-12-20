# LLM19 · Can an analyst defend a quarterly valuation?

A synthetic issuer moves USD 2 of operating costs to equipment. Reported
cash stays at USD 28. Under a replacement-only investment policy, the
estimated value of common equity rises from USD 738 to USD 838. The
difference hinges on whether the lower expense recurs. The filing itself
cannot establish that assumption.

## Reproduce the comparison

The first command needs the tools extra. The second needs the QAH extra
and two locally supplied GGUF files. No network access is needed.

```bash
.venv/bin/python -m examples.issuer_mission
.venv/bin/python -m examples.issuer_mission \
  --gguf outputs/models/smol-09816acd.gguf --gguf outputs/models/smol-7be6f65f.gguf
```

[The example](../examples/issuer_mission.py) crosses three operating
environments with two information cutoffs. At 12:00 UTC on May 10, 2024
the amendment has been published but has yet to arrive. At 16:00 UTC
on May 13 it becomes available. In the three environments, sales and
original cash costs are respectively 50/30, 76/51 and 45/29. The transfers
from operating costs to equipment are 2, 4 and −3. The assumed quarterly
costs of capital are 2%, 2.5% and 3%. Permanent adverse cost shocks are
3, 6 and 2 dollars per quarter.

The [host](../src/qfe_infra/issuer_mission.py) exposes the same evidence
and operation menus to the script and the models. Each analyst must cite
a filing, select a steady-state capital budget, choose a cash flow to
discount and identify counterevidence. Menu order varies with the evidence
digest and step. Subsequent observations reflect earlier choices. The
host computes the numbers and supplies the language for each structured
choice. The models do not write an open-ended research note.

Each run permits four decisions, four attempts, four calls, 1,024 total
tokens, 768 bytes per prompt and 60 seconds including interruptions.
Local inference uses greedy single-letter decoding through the existing
[QAH adapter](../src/qfe_infra/qah.py). The script uses no inference
tokens. The [task design](https://cs329z.stanford.edu/project.html)
motivates matched baselines, explicit success criteria and failure analysis.

## A separate valuation check

The [research tools](../src/qfe_infra/corporate/research.py) use
[linked statements](issuer_forecast.md) and [discounted cash flow](corporate_valuation.md).
Assume one composite unit per quarter, fixed sales and cash costs, no
taxes, interest or working capital, and replacement capex equal to
depreciation of USD 5. All opening cash is excess. The nominal debt
claim is callable at par. The cutoff governs information only. The first
payment is one full model quarter away, with no stub-period adjustment.

The independent review starts from the source transactions. It reconstructs
the latest eligible accounts, checks the four projected quarters and
compares the DCF with a level perpetuity. With unchanged equipment,
quarterly FCFF equals sales less cash costs less replacement capex.
Divide by the quarterly required return, add excess cash once and subtract
debt. The pro forma statements retain cash. Counting that future balance
again in the terminal value would duplicate the distributable cash flow.

In the first amended case, FCFF is 17 and operating value is 850.
Adding 28 and subtracting 40 gives 838. If input costs rise permanently
by three dollars without a price increase, common equity falls to 688.
Next-quarter CFO of 19 or less triggers reconsideration of the base
case. A market quote cannot substitute for this operating test.

## Authority and recovery

Create a mission with the sole `issuer_research` grant. There is no
holdout, order, shell, file path or arbitrary tool argument in the
model interface. Treat installed Python adapters and the private host
as trusted. A menu alone cannot isolate untrusted Python code.
The [checkpoint protocol](../src/qfe_infra/mission_store.py) records
an intent, receipt and applied choice. Confirmed work resumes without
a second inference. An unknown inference cost terminates the run.
This separation of requests and confirmed outcomes follows the
[Codex reconnection design](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md).
[Tests](../tests/test_issuer_mission.py) interrupt each boundary and
exercise expiry, cancellation, wrong evidence, changed adapters,
malformed costs, unavailable filings and altered claims.

Each private run directory holds the SQLite checkpoint, trace and summary.
The comparison includes approved reports only. Match the input digest,
model hash, budget and code revision before comparing arms. A rejection
means the submitted analysis failed at least one required check.

## Local results

Model IDs below are the first eight hexadecimal digits of the file SHA-256.
With llama-cpp-python 0.3.38, six tasks took 0.46, 2.18 and 4.43 seconds
for the three arms in table order, excluding initial model loading.
A second run gave the same choices, token counts and verdicts.

| Analyst | Correct citation | Replacement capex | FCFF | Operating challenge | Approved | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Script | 6 | 6 | 6 | 6 | 6/6 | 0 |
| SmolLM2 `2e8040ce` | 1 | 3 | 2 | 5 | 0/6 | 1,959 |
| SmolLM2 `2fa3f013` | 1 | 3 | 5 | 1 | 0/6 | 1,959 |

The four decision columns count selections independently. For example,
a valid challenge to an incorrect value still fails the numerical review.
Both models missed every amendment. The script knows the filing naming
convention and the prescribed steady-state policy. Six related cases
with one greedy pass per case cannot establish general analyst ability
or forecast accuracy. The [out-of-sample study](issuer_forecast.md)
scores a separate forecast task.
