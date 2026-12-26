# Research evidence

[Model index](models.md) · [Commands by question](workflows.md) · [Validation by revision](validation.md)

A model can price one claim well and still lead to a worse portfolio choice.
The studies below measure pricing, prediction, decisions and execution
separately. Each comparison uses its own units, data and information cutoff.

## Types of evidence

| Evidence | What is observed | What can be checked |
| --- | --- | --- |
| Synthetic benchmark | Known parameters, generated observations or scripted decisions | Formula agreement, numerical error, parameter recovery and behavior under controlled shocks |
| Historical replay | A specified local archive, release clock and sample | Estimates, errors or simulated balances conditional on that history and its coverage |
| Historical calibration with simulated outcomes | A dated estimate inserted into a specified model | The effect of the mapping on a scenario. Outcomes remain simulated. |
| Online provider check | A recorded request and response at a specific date | Access, parsing and reconciliation on that sample. Future availability and coverage remain open. |

For historical comparisons, use your own permitted copy of the archive.
Check its version and digest against the linked study. A later download may
contain revisions. The commands below read local files or generate inputs.
They need no provider credentials. Run them from an [activated checkout](getting_started.md)
and retain the printed report paths. Keep data, fits and reports private by default.

## Which policy experiment did the analyst run?

Use the [development checkout](workflows.md#choose-and-check-a-research-design)
for the comparisons below. Both use the quarterly household model available
in 0.3.0. The new experiments hold different quantities fixed.

* **Fix the quoted yield.** In the [synthetic 12-quarter study](policy_experiment.md#synthetic-checks-and-precision),
  a log rule innovation of 0.0025 raised the quarterly nominal yield by
  19.081914 bp on impact. Scaling the innovation once gave 25.000684 bp,
  outside the 0.000001 bp tolerance. Solving the nonlinear model again
  at the fitted innovation met the 25 bp target. Compare the implied
  consumption response by initial wealth with the response by current
  rank. Re-ranking allows changes in group composition.
* **Fix the rule innovation.** The [eight-quarter transfer](calibration_transfer.md#two-conditional-comparisons)
  changes balance targets and pension rules, solving for market clearing
  after each change. With synthetic inputs, the contribution attributed to
  the liquid balance target switched sign when moved from first to last.
  The same comparison with the [dated US reference](us_editions.md) and
  a synthetic receiving economy gave positive contributions in both orders.
  Neither design identifies a historical policy effect.

For either design, [record](claims.md) the intervention, input vintage,
target, realized path and tolerance. [Independent numerical checks](verification.md)
can challenge an equation or a timing assumption. They leave the choice of
institution and the interpretation of counterfactuals to the researcher.

## Monetary policy and market execution

Does a more detailed demand model improve forecasts and investment decisions
at the same time? In the [homebuilder example](../examples/monetary_policy_to_execution/README.md)
the answer varies across simulated histories. The reference path illustrates
why the choice of outcome matters.

### Reproduce the comparison

Run from the 0.3.0 source tree with the econometrics extra for intervals.
Omit `--intervals` for the base installation. Each invocation of the
generator needs a new directory.

```bash
work=$(mktemp -d)
python -m examples.monetary_policy_to_execution.generate "$work/data" --seed 3401
python -m examples.monetary_policy_to_execution.experiments "$work/data/public.jsonl" \
    --intervals > "$work/comparison.json"
python -m examples.monetary_policy_to_execution.run "$work/data/tape.csv" "$work/positions" \
    --dynamic --protection optimal --rule optimal
python -I -S examples/monetary_policy_to_execution/verify.py "$work/positions/study.json"
```

The [generator](../examples/monetary_policy_to_execution/generate.py)
produces operating disclosures and market prices under common shocks.
Prices have their own innovations. There is no rule forcing them toward
the analyst's valuation. The [analyst](../examples/monetary_policy_to_execution/builders.py)
uses a reference income grid, a mortgage affordability test and product
substitution to estimate new orders. Only the optional `--model` run
applies a solved household consumption response. The example assumes
one-way transmission from households to firms.

**Timing and sample.** Use 36 simulated quarterly reports from 2014Q4 to
2023Q3. The first decision is at 21:00 UTC on February 4, 2015. The final
mark is at 21:00 UTC on November 3, 2023. The filing and post-announcement
forecasts for three issuers give 210 errors against first releases of
operating cash flow (CFO). Those errors share outcomes. The account starts
with USD 100,000. Eight decisions lack sufficient training history. On
three more dates no margin in the feasible grid explains BAY's quote.
Abstention retains existing positions. The [comparison](../examples/monetary_policy_to_execution/experiments.py)
checks identical realized return vectors on 24 scored dates across all
eleven cases. This screen also restricts the factor benchmark. A strategy
that trades on every date faces a different opportunity set.

### Results on one public history

Mean absolute CFO error is in whole USD. Quarterly certainty equivalent
(CE) is in basis points. With risk aversion three, compute the mean of
gross account returns raised to −2 over **all 35 periods**, raise that
mean to −1/2 and subtract one. This includes idle cash, overnight moves,
unfilled orders and execution costs. The fee column covers commissions.
Spread and impact enter transaction prices.

| Case | CFO MAE | CE | Fills | Fees (USD) | Final NAV (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1,064,907 | 79.50 | 347 | 191.51 | 144,521.62 |
| No product model | 1,058,593 | 71.92 | 350 | 198.25 | 141,567.59 |
| Fixed coupon | 1,067,482 | 79.17 | 332 | 174.78 | 144,601.37 |
| Neither | 1,061,164 | 67.65 | 348 | 193.70 | 139,653.17 |
| Factor only | 1,064,907 | 68.03 | 344 | 193.08 | 140,619.93 |
| Valuation features | 1,064,907 | 73.11 | 352 | 192.22 | 140,597.19 |
| Dynamic production | 1,973,923 | 73.75 | 383 | 212.53 | 141,861.10 |
| Reduced exposure | 1,973,923 | 46.99 | 285 | 125.34 | 120,834.99 |
| Index puts | 1,973,923 | −23.55 | 469 | 213.56 | 98,278.07 |
| Scenario choice | 1,973,923 | 70.85 | 374 | 209.23 | 139,677.72 |
| Cost-minimizing schedule | 1,973,923 | 70.81 | 288 | 209.65 | 139,658.58 |

**Demand and financing.** The first four rows cross a 40% weight on
modeled orders with a floating quarterly coupon. The alternatives use
recent orders and leads alone or a fixed 1.25% quarterly coupon. Averaging
over both coupon assumptions, adding product choice raises CFO error by
USD 6,315.86 and CE by 9.56 bp. Floating interest changes them by
−USD 2,572.79 and +2.30 bp. The difference in differences is −USD 3.27
and −3.94 bp respectively. This changes analyst assumptions on a fixed
history. It does not estimate the causal effect of changing loan terms.

An early specification allowed every new order to close immediately.
The delivery cap then masked changes in estimated orders. After inspecting
that comparison we assumed only 35% of new orders were eligible in the
current quarter, in addition to opening orders net of cancellations.
The 18-unit cap remains. This is an exploratory timing assumption.

**Sensitivity.** Repeat the first two rows with seeds 3402 through 3411
and the same floating coupon. Product choice increased CFO error on all
ten histories. The CE difference ranged from −11.52 to +11.14 bp.
Five differences were positive, four negative and one zero. The number
of scored dates ranged from zero to 27. On seed 3406 neither strategy
traded. Including the inactive path makes the effect of the screen visible.

For a shorter replication, run the following in the checkout. The second
provider reads the same releases in reverse order. The comparison keeps
the coupon, production rule, investor and execution schedule fixed.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.monetary_policy_to_execution.experiments import summarize
from examples.monetary_policy_to_execution.generate import export
from examples.monetary_policy_to_execution.providers import tape
from examples.monetary_policy_to_execution.run import study
from examples.monetary_policy_to_execution.schema import SCHEMA

for seed in range(3402, 3412):
    with TemporaryDirectory() as folder:
        source = Path(folder) / "data"
        export(source, seed=seed)
        rows = tuple(tape(source / "tape.csv", SCHEMA))
    a, b = (study(rows, competition=value) for value in (True, False))
    assert [(s["origin"], s["actual"]) for s in a["scores"]] == [
        (s["origin"], s["actual"]) for s in b["scores"]
    ]
    x, y = summarize(a), summarize(b)
    print(seed, x["score_dates"], x["cfo_mae_usd"] - y["cfo_mae_usd"],
          10000 * (x["quarterly_ce"] - y["quarterly_ce"]))
PY
```

**Prediction.** The factor rule uses the previous quarter's price change.
The other rules add financial, valuation and macroeconomic features.
In the dynamic production cases, the equal mixture minus the factor rule
has a mean absolute return error difference of −0.00046 with a 95% interval
of [−0.00310, 0.00225]. The corresponding CRPS difference is −0.00061
with interval [−0.00231, 0.00117]. Both intervals include zero.
Average across issuers on each date, then use a circular block bootstrap
with four consecutive scored observations, 2,000 draws and seed 4201.
Dates can have gaps. These short series cannot establish predictive superiority.

### Where did the structural response matter?

Repeat the last row with and without a solved eight-type household response,
then repeat both cases with a regression tree added to the mixture. Use
the [Julia environment](economics.md#ce1) and the econometrics and ML extras.
Run in the same shell as the initial comparison.

```bash
summary=$(python -m examples.reference_models hank)
model="$(dirname "$summary")/model.json"
for variant in income hank tree both; do
    args=()
    if [[ $variant == hank || $variant == both ]]; then args+=(--model "$model"); fi
    if [[ $variant == tree || $variant == both ]]; then args+=(--tree); fi
    python -m examples.monetary_policy_to_execution.run "$work/data/public.jsonl" \
        "$work/$variant" --dynamic --protection optimal --rule optimal "${args[@]}"
    python -I -S examples/monetary_policy_to_execution/verify.py "$work/$variant/study.json"
done
```

On seed 3401 the consumption response changed three of 210 order forecasts.
For BAY at the November 4, 2019 decision, estimated orders rose from 17 to
18 but expected deliveries stayed at 17. The other two changes occurred
at the January 21, 2020 filing. All three left current production and
deliveries unchanged. The resulting CFO errors and account balances were
identical to those using the income grid alone. An order can affect
backlog without changing current cash flow. This experiment resets the
opening ledger at each filing.

The [delivery experiment](flagship_attribution.md) traces all three
differences to a single −50 bp announcement. At the baseline delivery
rate, rounding absorbed two changes and a binding cap absorbed the third.
Removing the cap changed terminal wealth by +USD 664.61 between the
matched arms. Making new orders immediately eligible as well changed
that difference to −USD 7.63. This sensitivity concerns an assumed
delivery rule in the synthetic economy.

Adding the tree increased return MAE from 0.08640 to 0.08757 on the
same 24 dates. CE fell from 70.81 to 58.63 bp. This comparison also
changes the number of draws in the mixture and the simulated index
residuals. It measures the effect of adding that specification to this
pipeline. It cannot isolate a general effect of using trees.

### From forecasts to the account

**Protection and execution.** The final five rows change production to
a two-period plan. Compare equities, half exposure, index puts and a
scenario-based choice among the three. The final row also changes the
execution schedule. Once orders fill differently the next account and
targets can change. Use the [fixed-order experiment](integrated_investment.md#phase-41--what-does-liquidity-change)
to isolate execution costs. Use the [agent experiment](integrated_agents.md)
to assess independent review and paper permissions on separate accounts.

**Transfer.** The two archives encode the same releases. Removing the
generator and changing the provider reproduces the report byte for byte.
A separate [subscription business](../examples/monetary_policy_to_execution/subscriptions.py)
replaces the operating model and the data. Sixteen quarters yielded seven
scored dates and 109 fills. Both businesses are synthetic. The historical
[household and GDP checks](reference_models.md) test individual inputs and
model restoration. Historical issuer forecasts, loan conditions and market
capacity for this strategy remain untested.

## What survives a change of model or sample?

The [replication study](replication.md) separates partial numerical
reproductions from method checks. Its [installed project](replication.md#a-separate-installed-project)
changes a forecast model and feeds only the resulting growth scenario
into a synthetic decision. The original issuer and investment comparisons
above retain their own designs.

| Evidence | Result and limit |
| --- | --- |
| [US household calibration](heterogeneous_us.md) | Matching aggregates left the modeled median liquid balance at 0.00188 times annual income versus 0.05958 observed. The same cross section supplies the untargeted comparison. |
| [GDP](us_editions.md#first-gdp-releases) and [three-observable forecasts](structural_nk.md) | The paired error intervals against autoregressive benchmarks all include zero. The quarterly GDP model covered 11 of 20 outcomes in its central 90% intervals. |
| [Industry pricing](professional_pricing_factors.md) | Scaling the SDF with the chosen state increased the RMS industry Euler error from 53.71 to 83.55 bp. This uses one retrospective US vintage. |
| [Operating cash flow](professional_issuers.md) | The pooled study scores 147 one-quarter and 118 four-quarter first reports. The four issuers exclude the bank. One historical dividend discrepancy remains unresolved. |
| [Execution](professional_execution.md) | A partial day of TAQ data supports spread and timing diagnostics. Queue and parent-order costs require further assumptions. |
| [Scientific review](model_missions.md) | Each of two local models answered 16 of 32 paired questions correctly. Both reversed every verdict under option reordering. Independent vetoes prevented unsupported approvals. |

## Issuer cash flows and claim prices

How much of a change in reported earnings should enter a valuation?
Follow the [issuer studies](corporate_finance.md) in three steps.

1. **Reconcile the disclosure.** In the [journal](issuer_accounts.md)
   capitalizing two dollars of costs increases earnings and CFO by two.
   Net cash after capex is unchanged at ten. In the separate SEC replay,
   190 of 300 annual flow checks had sufficient coverage and matched.
   Retained earnings adjustments remained unavailable.
2. **Test a forecast.** The [quarterly study](issuer_forecast.md#reference-runs)
   scored four direct methods on 25 one-quarter and seven four-quarter
   first releases across three issuers. A separate 48-quarter simulation
   compares a [product market](product_market.md) forecast with the same
   direct methods. At horizon one, linked and seasonal MAE were USD 140.68
   and USD 248.24. The linked model knows the shock process and observes
   cost and demand inputs. The historical archive lacks that information.
3. **State the financing and pricing assumptions.** In the [valuation study](corporate_valuation.md),
   3% growth requires 25% reinvestment at a 12% return on new capital.
   At an 8% WACC, operations are worth 1,500 for 100 of next-year after-tax
   operating profit. Reinvestment at 8% instead gives 1,250, the value at
   zero growth. The [issuer mission](issuer_mission.md) poses a different
   quarterly question. Its USD 100 change in common equity requires a
   permanent USD 2 saving at a 2% quarterly discount rate.

Two structural controls narrow the interpretation. The [borrowing model](dynamic_firm.md)
prices creditor recovery given a default policy. In the separate
[production economy](production_pricing.md), stock and bond replication
prices a held-out claim at 0.050963 real consumption goods. The constant
WACC comparison uses flat consumption and zero leverage. Neither experiment
estimates a public company's borrowing cost or expected equity return.

## Policy news and trading costs

**Synthetic benchmark.** [From policy news to a portfolio](../examples/policy_to_portfolio/README.md)
starts with [household rate exposures](macro_finance.md). It uses only
the initial responses to three shocks. Each response starts at steady
state. The synthetic index rolls a claim on these responses across
announcements. The dealer's discount factor and survey signal are explicit
assumptions made by the example. The underlying economy does not imply them.

In the reset design with seed 123, the price of a unit payment on tightening
is 0.33540. The out-of-sample mean discounted excess payoff is −0.03350.
The survey reduces mean squared gross return error by 1.208 × 10⁻⁶ relative
to pooled frequencies. The paired 95% block interval for survey minus
pooled loss is [−2.054, −0.409] × 10⁻⁶. It covers only sampling variation in
the 120 test losses on this path. Both rules use the same 240 training events.

| Cost per side | Survey fills | Survey slippage (USD) | Survey final NAV (USD) | Pooled final NAV (USD) |
| --- | ---: | ---: | ---: | ---: |
| 0 bp | 73 | 0.00 | 105,607.68 | 100,508.76 |
| 2 bp | 52 | 614.00 | 103,356.90 | 100,000.00 |
| 10 bp | 38 | 79.19 | 100,301.29 | 100,000.00 |

Higher cost per dollar can reduce total slippage when the investor trades
much less. The number of fills alone omits changes in order size. At 2 bp,
across seeds 0 through 9, survey MSE was lower on seven paths and final
NAV higher on nine. Seed 6 ended at USD 97,449.43 versus USD 100,000.00.
These are sensitivity checks under a simulated information advantage.
They do not estimate the value of a real survey or shock.

To repeat the sensitivity check, use the [standalone environment](getting_started.md#build-a-separate-research-project)
and keep each run's directory. The [tests](../tests/test_policy_to_portfolio.py)
change a future announcement and corrupt the cash, price and order records.

```bash
for seed in {0..9}; do
    report=$(python -I run.py --seed "$seed" --cost-bps 2)
    echo "$seed $report"
    python -I -S verify.py "$report"
done
```

## Pricing and investor welfare

**Phase 18C · Synthetic markets under two calibrations.** The [worked comparison](joint.md#18c--结构情景与同一投资者)
pairs two rules on identical realized payoffs. Only the initial 29 observations
can come from GDP releases. The process generating returns includes the
structural model being evaluated.

1. [Estimate shocks](models/economics.md#structural-shock-recovery--ce6) from
   simulated growth or first visible US GDP releases for 2014Q3–2021Q3, cut
   off on December 31, 2021 UTC. Insert posterior mean persistence and scale
   into a [consumption tree](equilibrium.md). This mapping is assumed. It
   leaves out parameter uncertainty.
2. Generate 400 model quarters. Use the first 240 to fit the empirical discount
   factor and [normalize both kernels](../src/qfe_infra/asset_pricing/kernels.py)
   to a training mean of one. On the remaining 160 measure the absolute mean
   of each kernel times the held-out interaction claim's excess return. This
   Euler error scores pricing after realizations are known.
3. Forecast a **different** claim's gross return under P. The [investment rules](models/pricing.md#equilibrium-prices-and-consumption-equivalent)
   use either conditional probabilities from the tree or the training distribution
   of excess returns plus the current safe return. Neither uses the realized
   kernels as trading signals. Freeze both rules after 240 quarters and compare
   the same 160 outcomes. Reset wealth to 100 each quarter, set relative risk
   aversion to 3 and charge one basis point on purchases. Simulation dates
   denote sequence only.

| Calibration | Rule | Absolute Euler error | Gross return MAE | Consumption equivalent |
| --- | --- | ---: | ---: | ---: |
| Synthetic | Structural | 0.02274 | 0.04249 | 101.8121 |
| Synthetic | Empirical | 0.02284 | 0.04213 | 101.8286 |
| GDP releases | Structural | 0.01659 | 0.08223 | 101.6671 |
| GDP releases | Empirical | 0.01767 | 0.08227 | 101.6564 |

The structural kernel has the lower pricing error in both scenarios.
The empirical rule holds cash in the first scenario and has higher welfare
there. The ordering reverses in the second. Both paired 95% intervals for
the MAE difference include zero. These comparisons establish no historical
investment advantage.

### Recompute the three scores

Prepare [Julia and the project depot](economics.md#ce1) and the
`econometrics` extra. The first command runs on generated inputs. For the
second calibration supply `GDP_GROWTH` as the local
[A191RL1Q225SBEA archive directory](empirical_validation.md#离线复现)
containing `manifest.json` and `response.json`.

Save the following as `check_scores.py` in your own project directory.
It reads the exported observations, discount factors and decisions. It
reconstructs terminal consumption from the purchase and the realized payoff,
then checks the published scores. The [policy tests](../tests/test_joint_policy.py)
separately verify optimality and the training cutoff.

```python
import json
from pathlib import Path
import sys

import pandas as pd

report = Path(sys.argv[1])
summary = json.loads(report.read_text())["policies"]

def read(name):
    return pd.read_csv(report.parent / f"policies_{name}.csv", index_col="date")

sample, kernels, accounts = map(read, ("sample", "kernels", "accounts"))
assert kernels.index.equals(sample.index) and sample.index.is_unique
assert kernels.training.tolist() == [True] * 240 + [False] * 160
test = sample.iloc[240:]
assert test[["safe", "news", "interaction"]].notna().all().all()
gross = test.safe + test.news

for rule in ("structural", "empirical"):
    book = accounts[accounts.rule == rule]
    assert book.index.equals(test.index)
    assert book[["forecast", "purchase", "terminal"]].notna().all().all()
    assert kernels.loc[test.index, rule].notna().all()
    moment = (kernels.loc[test.index, rule] * test.interaction).mean()
    mae = (book.forecast - gross).abs().mean()
    cash = 100 - 1.0001 * book.purchase
    terminal = cash * test.safe + book.purchase * gross
    assert (terminal - book.terminal).abs().max() < 1e-10
    equivalent = (terminal ** -2).mean() ** -0.5
    stats = summary["performance"][rule]
    assert abs(abs(moment) - summary["pricing"]["held_out_euler_rms"][rule]) < 1e-10
    assert abs(mae - stats["mae"]) < 1e-10
    assert abs(equivalent - stats["consumption_equivalent"]) < 1e-10
    print(rule, round(abs(moment), 5), round(mae, 5), round(equivalent, 4))
```

From the checkout, set `CHECK` to the path of your saved script. Start with
the synthetic calibration. The command prints one line per rule in the order
of the three numeric columns above.

```bash
CHECK="$HOME/qfe-study/check_scores.py"
report=$(python examples/joint_research.py --study policies)
python "$CHECK" "$report"
```

To repeat with historical calibration, change only the input and keep both
reports. The `--fred` argument selects an existing archive.

```bash
report=$(python examples/joint_research.py --study policies --fred "$GDP_GROWTH")
python "$CHECK" "$report"
```

## Historical comparisons

### Size and value on held-out industries

**Phase 24 · Historical, single vintage.** Does adding SMB and HML to the
market factor reduce monthly pricing errors? [Two-pass estimation](models/empirical.md#monthly-industry-portfolios)
uses 25 size and value portfolios for risk prices. The 49 test industries
contribute their own past returns for estimating exposures. A forecast for
month *t* uses inputs through *t−2*. The study assumes a publication lag and
uses the **202610** archive throughout. It cannot recover the vintages
actually available in each historical month.

With `.[econometrics,research]`, set `FRENCH` to the directory of
[matching ZIPs](empirical_pricing.md#离线复现). Omit `--daily-audit` if you
have only the four monthly files.

```bash
python examples/empirical_pricing.py --french "$FRENCH" --daily-audit
```

In `forecasts.csv`, retain the 605 common scored months from August 1974
through December 2024. Average actual minus predicted excess returns **within
each industry first**. Take the root mean square across 49 means and multiply
by 10,000 for basis points. The [monthly errors](empirical_pricing.md#风险价格与评分日历)
are 20.522 bp for the market and 24.699 bp for three factors. The paired change
is **+4.177 bp** with a 95% interval of **[−4.189, +8.694] bp**. This leaves
the sign uncertain. Pooling monthly errors before taking the RMS also
includes within-industry variation in forecast errors. The optional
[daily check](empirical_pricing.md#预设组合与核验) also found 60 portfolio-month
discrepancies beyond rounding bounds.

### GDP first releases and a hypothetical decision

**CE14 · Historical forecasts, simulated utility.** Compare a real business
cycle model and AR(1) at identical information dates. Fit through 2018Q2.
[Freeze](empirical_validation.md#冻结和共同评分日历) the posterior weights
and AR coefficients. Each subsequent release updates the filtered state and
lags. A later revision is a separate sensitivity target. The original score
uses the first visible growth rate.

Use the same Julia setup and GDP archive as above. This study has its own
training cutoff. The default without `--fred` generates synthetic revisions.

```bash
python -m examples.empirical_validation --fred "$GDP_GROWTH"
```

In `scores.csv` pair the 25 targets from 2018Q4 through 2024Q4. The primary
RBC minus AR difference in mean absolute error was **−0.679 annualized percentage
points** with a 95% interval of **[−2.057, +0.236]**. For an action *x* and
actual growth *g*, the study assumes net utility *x(g−2) − x² − 0.1|x|*.
Mean utility rose **1.151** units with interval **[−1.465, +5.013]**.
Removing 2020Q3–2021Q2 [reversed both signs](empirical_validation.md#事后敏感性--连续四季的影响).
The small sample and hypothetical objective limit interpretation.

Both historical studies use paired circular block resampling conditional on
the fitted predictions. Phase 24 draws 12-month blocks from the original
617 candidate months, then reapplies the common scoring mask. Sampling only
the 605 scored months changes the interval. CE14 resamples four-quarter
blocks of mature targets. Neither interval includes refitting uncertainty.

## Other checks and their limits

| Question | Evidence and reproduction | Boundary |
| --- | --- | --- |
| Does a numerical price converge? | [European options](derivatives.md#reproduce-the-benchmark) compare a synthetic USD 10.45058 analytic call with Monte Carlo and finite differences. | The parameters and generating law are known. A dated [surface fit](derivatives.md#dated-european-surface) is a different check. |
| Can search inflate apparent performance? | [Fixed-family diagnostics](reliability.md#离线运行) retain the full validation family, failures and the winning rule. | The final sample stays sealed. [Dependence assumptions](search_diagnostics.md#夏普门槛和依赖敏感性) affect the selection diagnostics. |
| Do allocations survive costs and constraints? | The [six synthetic accounts](../README.md#six-account-study) use matched dates. [Capacity](capacity.md#离线复现) varies capital, loans and costs on historical prices. | Borrowing terms and fills remain assumptions. A scenario threshold cannot establish historical capacity. |
| Do independent ledgers agree? | [Three historical stocks](account_integrity.md#重放) over 753 sessions gave exact paper versus Decimal agreement and daily NAV differences below USD 9e−11. | Selected survivors, simulated executions and a restricted account design. Separate [synthetic cases](../tests/test_target_execution.py) check position limits across fills at one open. |
| Does a model follow the mandate? | A [rule and two local models](models/agents.md#annual-mandates) faced 28 defensive triggers on AAPL and 23 on CAT. | The rule responded to all 51 triggers. Neither model chose defense. The second window was exploratory. Recovery and decision quality are scored separately. |

## Provider and client coverage

- **Recorded online checks.** On December 13, 2026, [Tiingo](real_data.md#a--tiingo)
  covered 21 sessions and two corporate actions. [SEC](real_data.md#bd--证券历史sec-与估值)
  quarterly flows reconciled to one annual filing. [FRED and ALFRED](real_data.md#eh--宏观数据利率与公告)
  supplied four versions of one GDP quarter. These dates describe past
  requests. Replay from saved responses before requesting new data.
- **Historical archives.** The [expanded pilot](history_pilot.md) covers
  20 selected stocks for 2015–2024 and a separate exit example. One
  [TAQ sample](taq_sample.md) covers part of a single day. It cannot calibrate
  execution across the daily history. Survey and [13F](public_surveys.md)
  archives have separate availability and identification limits.
- **Unverified connections.** The [Alpaca paper adapter](external_paper.md)
  was checked with offline responses. The [client matrix](llm_agents.md#外部客户端)
  separates native discovery and execution from SDK transport.
  [Antigravity CLI](validation.md#antigravity-cli) read one synthetic plan.
  [Outstanding checks](roadmap.md#llm2--outstanding-native-client-verification)
  include recovery, replay and access denial. No live orders are involved.
