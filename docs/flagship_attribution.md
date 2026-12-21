# How did three order changes reach the delivery desk?

In the [builder study](../examples/monetary_policy_to_execution/README.md),
the household response changed three of 210 order estimates. None changed
current deliveries. Two estimates landed on the same integer number of homes
eligible to close. The third reached a binding sales limit. One of the two
rounding cases also faced that limit. These mechanisms have different
implications for outstanding contracts.

## Replay the matched design

Start in the checkout with the [CE1 environment](economics.md#ce1).
The solver requires Julia. An analyst with a verified benchmark snapshot
can reuse its `model.json` and run the analysis in Python alone.

```bash
work=$(mktemp -d)
python -m examples.monetary_policy_to_execution.generate "$work/public" --seed 3401
summary=$(python -m examples.reference_models hank --output-dir "$work/models")
model="$(dirname "$summary")/model.json"
for source in public.jsonl tape.csv; do
    python -m examples.monetary_policy_to_execution.attribution \
        "$work/public/$source" "$model" > "$work/$source.json"
done
cmp "$work/public.jsonl.json" "$work/tape.csv.json"
```

The [analyst](../examples/monetary_policy_to_execution/attribution.py)
reads public data only. Run the full 36-quarter history with the
[original decision rules](research_evidence.md#where-did-the-structural-response-matter)
for dynamic production, optimal protection and optimal scheduling. The
last quarter marks the account. For each of the preceding 35 quarters
there are three firms and two forecasts per firm, at the filing and at the
subsequent decision close. An estimate for the same issuer and target can
therefore appear twice.

Compare the reference income grid with a solved eight-type CE5 response
in each of four delivery regimes. Every replay uses the same synthetic
releases and executable quotes. The host compares dated information sets,
opening ledgers, disclosures and order inputs, checks the operating policy
against the original implementation and runs the [independent account and
forecast verifier](../examples/monetary_policy_to_execution/verify.py)
on all eight replays. The JSON and reverse-order CSV runs produced identical
reports. These are deterministic regressions on one simulated history.

As a separate regression, rerunning the [eleven original cases](research_evidence.md#results-on-one-public-history)
reproduced all five columns at the published precision and the 24 common
scoring dates. The default stock account ended at USD 144,521.62.
Adding the optional tree to the dynamic, protected pair reproduced return
MAE of 0.08757 and quarterly certainty equivalent of 58.63 bp in each arm,
with the same three changed order forecasts. The interventions below use
the original ensemble without the tree.

## One announcement, two forecast dates

The response holds prices, the mortgage quote, direct policy exposures and
the announced annual surprise fixed between arms. A quarter of the surprise
enters the model as a log innovation with geometric persistence. A household's
impact consumption change relative to baseline scales its annual budget.
It changes both the affordability test and the utility model, which uses
income-dependent price sensitivity and a shifted outside option. A
zero-innovation run with the solved types reproduces the grid's shares.
Direct summation of household odds reproduces the model's endpoints within
1e−11 expected buyers per 100 potential customers.

The model moved expected demand in all 189 issuer forecasts with a nonzero
surprise. The analyst gives those expected buyers a weight of 40% and the
filing and leads forecast 60%, then rounds to whole contracts. Only three
counts changed. Rounding expected demand alone would have changed six.
Those comparisons use different levels of the demand forecast.

| Forecast in UTC | Issuer | Expected buyers, grid → response | Blended estimate | Orders | Eligible deliveries before cap | Delivered | Closing backlog |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019-11-04 21:00 | BAY | 21.246 → 21.259 | 17.4983 → 17.5038 | 17 → 18 | 17 → 17 | 17 → 17 | 11 → 12 |
| 2020-01-21 19:00 | ASH | 25.669 → 24.710 | 18.6674 → 18.2841 | 19 → 18 | 19 → 18 | 18 → 18 | 13 → 12 |
| 2020-01-21 19:00 | CEDAR | 13.947 → 16.801 | 16.9789 → 18.1204 | 17 → 18 | 20 → 20 | 18 → 18 | 13 → 14 |

All three use the **same** −50 bp announcement received at 19:23 UTC on
November 4. The filing forecast in January applies the latest surprise again
to updated product prices. This convention assumes the same impact response
at the next filing. Restricting the impulse to announcements after each
filing's underlying quarter end leaves only the November change. Neither
convention estimates the decay of a mortgage demand shock.

The November change crossed a rounding threshold with unchanged feasible
products. In January, CEDAR became affordable to one additional type,
drawing buyers away from both rivals. To separate the eligibility test
from the utility response, `mapping` records estimates and integer orders
in the order **neither, eligibility alone, utility alone, both**. Each
continuous effect averages the change when its channel enters first and
last. The effects add to the total change in expected buyers. Enabling
eligibility alone changed three order counts, including a January decline
for BAY that disappears with both channels enabled. Utility alone changed
one. Counts after rounding need not add up.

## Current delivery and a conditional backlog path

The current opportunity equals opening contracts net of cancellations
plus 35% of gross orders rounded to whole units, capped at 18. Both 17
and 18 new contracts contribute six units. The dynamic program also sees
gross orders as next period's demand scenario. Production decisions stayed
the same in all three pairs. Each arm ended with 288 fills, USD 209.65 of
fees and USD 139,658.58 in account value. All CFO errors, return scores,
events and balances matched.

Every filing resets the opening position to disclosed amounts. For a
separate continuation, carry each of the six **projected** closing positions
forward two more quarters from its original cutoff. Hold the last disclosed
gross intake, projected cancellations subject to available contracts, prices,
unit costs, credit and the coupon fixed. Replan and reconcile contracts,
inventory, accruals and cash each period. These paths never feed the account
or read the next disclosure.

With the original limit, BAY delivers one more home in the first continuation
quarter and ASH one fewer. CEDAR still delivers 18 in both arms and carries
the extra contract into the second quarter, when deliveries rise from 17
to 18 and CFO rises by USD 110,546. Removing the limit only during continuation
brings that delivery forward by one quarter. This exercise assumes all
surviving prior contracts become eligible. Completion delays, endogenous
cancellations and new demand could change the timing.

## Which signal reaches a portfolio?

Vary the fraction of new contracts that can close immediately and the
18-home delivery limit independently. Keep plant capacity, financing and
opening inventories in force. Each row compares response against income
grid **within** a regime. Target counts refer to decision dates with
different submitted targets. The final column is the paired difference in
terminal account value in USD.

| Eligible fraction | Delivery limit | Changed CFO errors | Changed close valuations | Changed FCFE revisions | Changed return panels | Changed targets | Account difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 35% | 18 | 0 | 0 | 0 | 0 | 0 | 0.00 |
| 35% | none | 1 | 0 | 1 | 12 | 1 | +664.61 |
| 100% | 18 | 0 | 0 | 0 | 0 | 0 | 0.00 |
| 100% | none | 1 | 0 | 1 | 12 | 5 | −7.63 |

At 35% without the cap, ASH deliveries fall from 19 to 18. Filing-date
forecast CFO falls by USD 51,496. With immediate eligibility and no cap,
stock plus production capacity prevents extra sales at BAY and ASH.
CEDAR deliveries rise from 31 to 32. Both changes affect the January
filing forecast. The February 4 decision still uses the same latest
valuation in each pair, but the change from the prior forecast enters
the integrated predictor. The first differing scenario panel is dated
February 4, 2020 in both cases. The first target changes occur much later,
on August 4, 2023 and February 4, 2022 respectively. Subsequent targets
can depend on realized positions and cash.

All interventions concern analyst assumptions. The archive omits buyer
identities, contractual completion schedules and counterfactual market
clearing. One announcement and repeated forecast vintages cannot identify
the macroeconomic effect of a rate change, establish the best mapping or
support a claim of investment skill.
