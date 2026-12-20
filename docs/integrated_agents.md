# Can an analyst defend an investment decision?

A synthetic issuer trades at USD 100. Its first annual free cash flow to equity
(FCFE) is USD 9 per share. At a 10% cost of equity and 2% annual growth,
the conditional value is USD 112.50. A one percentage point increase
in the cost of equity removes the entire valuation gap. The separate
physical return model forecasts 3.5% over the next quarter. Which evidence
should enter a quarterly investment decision?

[LLM20](#llm20--shared-research-operations) supplies the calculations.
[LLM21](#llm21--research-and-independent-review) asks an analyst to choose
a model, payment, challenge, return source and action. [LLM22](#llm22--matched-evaluation)
adds a separately authorized paper decision and delayed scoring.

## LLM20 · Shared research operations

Run the following with the base package from this checkout.

```python
from qfe_infra.integrated_research import ResearchTools, benchmark

tools = ResearchTools(benchmark())
for name in ("sources", "models", "calibration", "demand", "forecast",
             "valuation", "discount_stress", "margin_stress", "volume_stress", "risk"):
    receipt = tools.call(name)
    print(name, receipt["as_of"], receipt["result"])
```

The host supplies a frozen [Brief](../src/quant_engine/integrated_research.py).
Its source identifies the joint observation and forecast packet. The host must
first select public data at the cutoff, retain the inputs and set availability
to the latest receipt or computation. A single timestamp cannot establish
the provenance of private inputs. Both histories are optional and ordered
from earliest to latest. A later packet requires a new mission.

- **Models.** Pass `snapshot=path` to `ResearchTools` for a trusted
  [reference model](reference_models.md). The loader checks the model revision,
  date and numerical evidence. A fitted RBC snapshot exposes posterior summaries.
  A two-asset HANK snapshot also reports household MPCs and consumption changes
  for its own model-period innovation. Directly treating that log innovation
  as a change in annual lending rates fails review.
- **Demand.** The optional pairs contain annual financing rates in decimals
  and strictly positive sales units. NumPy least squares fits log units on
  the rate with an intercept. The host checks the slope by centered sums,
  then applies it to the latest quantity. Fewer than three observations or
  inadequate rate variation withhold the scenario. The slope is descriptive.
  An identification strategy would be needed for a causal claim.
- **Forecast and valuation.** A supplied normalized FCFE starts a three-year
  constant-growth projection, followed by a growing perpetuity. The equity
  discount rate and growth rate are effective annual decimals. The host checks
  the independent identity `value × (discount − growth) = next FCFE`
  and the reverse price identity at relative tolerance `1e-11`. Growth
  implied by the quote is conditional on the other inputs. A nonpositive
  first payment or nonpositive discount spread withholds the DCF.
- **Counterevidence.** Raise the equity discount rate by the magnitude of
  the assumed rate shock, reduce the operating margin by one percentage
  point or transmit a fitted sales decline to FCFE. These are separate
  permanent stresses. The operating cases assume proportional cash flows.
  The example yields USD 100, 105 and about 107.20 respectively.
- **Risk.** The analyst receives the independently supplied simple P return
  and standard deviation for one quarter from the subsequent open. A
  valuation gap alone cannot replace that forecast.

For MCP clients install the `mcp` extra and launch a dedicated stdio process.

```bash
.venv/bin/python -I -m qfe_infra.lab.integrated
```

Use this command and its arguments as the server in a host-controlled
client configuration. The default input is synthetic. The host may supply
`--brief packet.json` (the JSON encoding of `dataclasses.asdict(brief)`)
and `--snapshot model.json`. Authorize the client to see the entire
packet and selected model metadata before starting the process.
The [server](../src/quant_engine/lab/integrated.py) lists ten zero-argument
`research_*` operations. Calls carry the same cutoff and packet digest
as Python. It counts rejected calls against the default 32 calls in 90
seconds per session. Invalid arguments, model paths, holdout requests and
order requests from the client are denied. There are no tools for writing
or resuming a mission in this server. The original Lab endpoint remains
separate. Restrict shell, storage and network permissions independently.

The [stdio tests](../tests/test_integrated_mcp.py) check both negotiation
modes in MCP Python SDK 2.3.0 against every Python operation, then attempt
a cutoff change, holdout access, trading and a budget overrun. These local
SDK tests leave native client coverage unchanged. The interface follows
the [MCP tool specification](https://modelcontextprotocol.io/specification/2025-11-25/server/tools).

## LLM21 · Research and independent review

Install the `tools` extra to run a durable mission.

```python
from qfe_infra.integrated_mission import RESEARCH, Script, approved, create, resume, review
from qfe_infra.integrated_research import benchmark

brief = benchmark()
adapter = Script(brief)
root = "outputs/integrated-demo"
key = create(root, brief, adapter, permissions=RESEARCH)
resume(root, key, brief, adapter, permissions=RESEARCH, max_steps=2)
result = resume(root, key, brief, adapter, permissions=RESEARCH)
if result["status"] == "completed":
    report = approved(root, key)
    assert not review(brief, report)
    print(report["challenge"], report["intent"])
```

The [host](../src/quant_engine/integrated_mission.py) computes the admissible
evidence before inference. A planner sees bounded questions with evidence
that reflects earlier choices. The ordering rotates by packet and step.
The planner can choose a downside and a proposed action. The host writes
the structured claims and checks every choice, even when the final action
happens to be correct. Independent valuation and demand identities run
before the report is released. Replaying `review` checks each published
field, including source, assumptions, counterevidence and intent.
The exercise evaluates structured choices within one economic hypothesis.
It does not measure open-ended writing or unrestricted tool planning.

The [QAH menu loop](../src/quant_engine/qah.py) shares its checkpoint
protocol with [issuer research](issuer_mission.md). Record intent before
an inference and its receipt before applying the choice. An interruption
with unknown usage closes the mission. A confirmed choice resumes once.
The host checks cancellation, expiry, package identity, model identity,
grant and evidence on recovery. Restrict access to trusted Python adapters,
private mission stores and model files. This follows the separation of
requests and completed events in the
[Codex App Server](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md).

## LLM22 · Matched evaluation

Run the [six synthetic cases](../examples/integrated_mission.py) with
the script alone or supply local models with the `qah` extra.

```bash
.venv/bin/python -m examples.integrated_mission
.venv/bin/python -m examples.integrated_mission \
  --gguf outputs/models/smol-09816acd.gguf --gguf outputs/models/smol-7be6f65f.gguf
.venv/bin/python -m pytest -q tests/test_integrated_mission.py tests/test_integrated_mcp.py
```

The example explicitly enables isolated paper replay and scoring on its
own synthetic cases. In Python, `evaluate(root, brief)` gives research
access only. A paper arm needs `paper=True`. A realized return requires
both a separate `Outcome` and `score_as_of` at or after receipt of its
closing quote. The outcome never enters a question or checkpoint.
Cases vary expected returns, volatility, missing evidence and opening
liquidity. They share the same USD 100 quote and operating assumptions.

| Arm | Additional instruction or authority |
| --- | --- |
| Deterministic | A predeclared rule reads the same packet. |
| Directed | A fixed analyst instruction requests the rate stress. This simulates human direction. |
| Research | The planner chooses its own challenge. The host evaluates the proposal in a shadow account. |
| Paper | A sixth choice sizes a position in an isolated paper account with separate risk checks. |

The first three arms have five questions. The common ceiling is six
decisions, calls and attempts, 2,048 tokens, 1,280 bytes per prompt and
90 seconds including downtime. Local greedy decoding uses one answer
letter per question and no paid calls. With no GGUF, all four arms use
the script for an offline control. The design follows the task definition,
comparison and error analysis guidance in
[Stanford CS329Z](https://cs329z.stanford.edu/project.html).

The example mandate abstains on missing return evidence or unsupported
DCF, exits at an expected loss of at least 10%, halves exposure below
−1% expected return or above 25% volatility, adds exposure above 1%
expected return and otherwise holds. Apply those rules in order.
A new purchase may target 25% or 15% of wealth, subject to a 4%
quarterly target volatility contribution. Rejected research leaves
prior shares exposed. A rejected report never authorizes an order.

Each case starts separately with USD 100,000, about 10% in one stock
and the rest in cash. Quotes are rounded to eight decimals. The opening
order is capped at USD 20,000 and may fill partially. The
[paper settlement engine](../src/quant_engine/paper/settlement.py) charges
commissions and applies its own exposure limits. An independent check
rebuilds closing wealth from prior shares times the opening gap, filled
holdings times the subsequent price change and fees, exactly in integer
USD atoms. The sample assumes no corporate actions and no interest.
The longer [supervised account study](paper_management.md) handles
persistent authority. These isolated comparisons do not modify the
flagship portfolio or grant live account access.

## What passed review?

Two local runs using llama-cpp-python 0.3.38 reproduced the same choices,
token counts, review outcomes and account scores. The model labels use
the first eight digits of the GGUF file SHA-256. Counts below cover six
cases per arm. Tokens include the prompt and answer. Times exclude model
loading and the separate scoring pass.

| Analyst | Directed approvals | Research approvals | Paper approvals | Tokens by arm | Seconds by arm |
| --- | ---: | ---: | ---: | --- | --- |
| Script control | 6 | 6 | 6 | 0 / 0 / 0 | Varies by host |
| SmolLM2 `2e8040ce` | 0 | 0 | 0 | 3,826 / 3,790 / 4,510 | 5.44 / 5.20 / 6.26 |
| SmolLM2 `2fa3f013` | 0 | 0 | 0 | 3,821 / 3,785 / 4,505 | 14.72 / 14.58 / 17.17 |

The script completed all six deterministic cases with four fills and
USD 7.02 in fees. In the thin case the order for 50 shares filled 20.
The first model substituted an unsupported return source five times
in the research arm. The second chose the wrong cash flow five times.
Both violated the investment mandate in five cases. The paper sizing
check flagged four and five proposals respectively. Neither model
produced an approved order. These small, related exercises establish
specific failure modes under one decoding setup. They cannot rank
general analyst ability or demonstrate an investment advantage.

## Can an analyst change the portfolio under review?

The [flagship project](../examples/monetary_policy_to_execution/README.md#an-independent-analyst)
offers a separate case. Start from the [four-way comparison](research_evidence.md#where-did-the-structural-response-matter)
with the household solution and the regression tree. Add `--agents --paper --score-agent`
to the last study command and use a new output directory. Repeat with
`--gguf "$MODEL_FILE"` for each local analyst. These options authorize
the isolated simulated exercise and the subsequent outcome check.

At 21:00 UTC on August 4, 2023 in the synthetic calendar, the script
bought 355 shares of ASH on top of 236 existing shares. At the November 3
mark the paper account held USD 99,319.14 after USD 7.10 in fees.
Both local models failed review in the directed, research and paper arms.
Each paper proposal lacked counterevidence, used an unsupported return
source and violated the mandate. The blocked accounts retained 236 shares
and ended at USD 99,738.04. The blocks happened to limit losses in this case.
Review evaluates a proposal using the evidence available at the time.
A later gain or loss cannot validate its reasoning.

Removing the separate analyst results left identical portfolio reports
for the script and both local models. This checks isolation of the host
portfolio on one case. Keep this observation separate from the six
benchmark tasks above.
