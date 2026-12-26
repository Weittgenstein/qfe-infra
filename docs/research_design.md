# Method selection before estimation

For a question about policy and spending, ask whose spending, relative to
what baseline, over which horizon and following which innovation. National
accounts describe the aggregate. A household survey can identify a stock
distribution under its sampling assumptions. Neither alone identifies
the household response to an exogenous change in rates.

Start with [a conditional proposal](../examples/study_design.py).
`python examples/study_design.py` compares a local descriptive calculation,
a blocked structural extension and a justified decision to stop. The host
declares data and authority. An agent can submit the same design to the
[offline reviewer](../src/qfe_infra/research_design.py) without a model call.
A reviewable design still requires scientific review.

| Objective | Minimum evidence | What warrants another method? |
|---|---|---|
| Characterize historical co-movement | Dated release histories, a comparison period and an uncertainty calculation | Dynamic responses need lags, a horizon and an innovation. Check overlapping outcomes. |
| Identify a policy effect | A defensible surprise series, exclusion argument and pre-trend tests | Check alternative information shocks before attributing a local projection to policy. |
| Evaluate an unobserved institution | Asset mapping, transition assumptions and a model that actually includes that institution | Compare steady states and out-of-target moments. Test the [rate actually achieved](policy_experiment.md). |
| Attribute an equity revaluation | Initial holdings, portfolio adjustment and a repricing mechanism | Inspect both HANK methods. Locked balances do not provide a free stock allocation margin. |
| Explain a trading loss | Transactions, flows and marks at the same cutoff | An account reconciliation can suffice. Portfolio optimization cannot recover a missing fill. |

Use `discover("inspect", key)` to check a proposed catalog method and its
conditional edges. Inspect `discover("evidence", key)` for an independent
challenge. A direct specialist library can be the shortest sound route.
A missing index entry leaves support unknown. A user must justify the
inputs, causal restriction and escalation evidence in substance.
The [checks](../tests/test_research_design.py) enforce structure and declared
prerequisites only. No path executes code or opens a holdout.
