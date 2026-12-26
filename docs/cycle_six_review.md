# Cycle six · Architecture and transfer review

The [acceptance criteria](cycle_six.md) ask whether a researcher can follow
the computation, challenge its assumptions and use it from a separate project.
The [ten readings](teaching.md) pair a successful calculation with a failure
that matters economically. The [validation record](validation.md) separates
local software checks from observed client behavior.

## What changed in the architecture?

The [same static inventory](../tools/architecture.py) on the 0.3.0 tree and
on the candidate counts syntactic imports, including those inside functions.
It cannot measure runtime coupling. The private-name column counts distinct
imported names per importing module across package boundaries. It includes
version imports and misses indirect access through object attributes.

| Source | Python modules | Directed import edges | Cross-package private names | Nontrivial strongly connected components |
|---|---:|---:|---:|---:|
| 0.3.0 | 302 | 963 | 83 | 4 |
| Cycle six, client trial | 314 | 1,006 | 36 | 4 |
| After adding the top-level CLI entry | 314 | 1,007 | 36 | 4 |

All four [dependency groups](engineering_review.md#baseline-and-decisions)
retain their original members. Domain algorithms can run without a catalog
service or a model client. The [direction test](../tests/test_architecture.py)
checks selected layers and direct imports in the examples. It cannot prove
the absence of transitive dependencies. The new public numeric and table
helpers have no internal dependencies. The expanding [EWMA optimization](engineering_review.md#a-refactoring-that-follows-from-the-mathematics)
retains the forecast clock and has no effect on GARCH estimation.

**A compatibility cost.** The RBC archive pins the complete bytes of its
[study module](../src/qfe_infra/economics/study.py). Updating even the import
path of its report writer would invalidate prior research. The old path
delegates to the public function. Keep this import until the next reviewed
source migration. A [regression check](../tests/test_reference_models.py)
covers all three released sets of source hashes. Never approve an unknown
revision merely because it reports the same package version.

**Remaining debt.** Data and economic modules still share private timestamp
helpers. Inference and asset-pricing modules share bandwidth and Wald
calculations. Check timezone interpretation, small-sample corrections,
restrictions and rank handling before extracting more functions. Keep a
separate covariance calculation for [verification](verification.md).
The account and mission cycles still need care when changing ownership of
risk limits or effects. The static counts alone cannot qualify a refactor.

## Where is a library useful if the analyst can implement the algorithm?

| Question | Reusable constraint | When to use something else |
|---|---|---|
| Has policy reached a quoted yield? | [CE27](policy_experiment.md) separates an innovation from a realized rate, tests a solved branch and reconciles wealth groups. | A reduced-form estimate needs a shock design and data. A quarterly liquid-saving economy lacks endogenous equity choice. |
| Can a fitted economy travel? | [CE28](calibration_transfer.md) compares excess demand and renewed clearing and checks interactions between changes. | The receiving institution must define pension eligibility, sampling and parameter transport. |
| Does a calculation support a sentence? | [Research facts](claims.md) retain vintages and a realized design. Independent controls challenge covariance, timing and numerical values. | Use the specialist directly for a standard fit. Review identification and interpretation independently. |
| Does an order change spendable cash? | [Intent](decision_audit.md), receipt, [entitlement and payment](settlement.md) have distinct clocks. | Keep venue, tax and calendar rules with the project. Actual liquidity requires observations beyond a ledger. |
| Can work resume after interruption? | [Recovery](recovery.md) reconciles prepared and published citations with a budget and an explicit grant. | Unobserved external effects need authoritative receipts. A repeatable local calculation is a narrower case. |

For a short scalar calculation a few lines of code can be easier to audit.
An indexed method earns reuse only when its assumptions fit and the checks,
timing or transfer benefits justify the additional work. Keep the raw formulas
visible and preserve a viable route to an external library or abstention.

## An extension outside the flagship

Take the stock hedge of 100 European puts in a synthetic USD sleeve with
AUD reporting. The option book stays outside this ledger. At the close the
underlying and strike are both USD 100. With zero dividends, three months
to expiry, 20% annual volatility and a 2% continuously compounded rate,
the put delta is $-\\Phi(-0.1)$. The nearest whole-share hedge buys 46 shares.
Hold that decision fixed while moving the next open between USD 90 and 110.
Assume a partial fill of 35 shares and a single USD 3 charge. Execution is
unidentified without the assumed allocation.

At AUD 1.50 per dollar the USD 6,000 opening balance becomes AUD 8,995.50
after fees at the trade mark. Paying the obligation leaves wealth unchanged
with marks and FX fixed. At a later USD 111 close and AUD 1.52 per dollar,
the gain in AUD for execution price $p$ is

$$
1.52 [35(111-p)-3] + (1.52-1.50)6000.
$$

This gives AUD 1,232.64 and 168.64, respectively. Feeding the realized
opening price into the previous close fails the clock check. The
[portable regression](../tests/test_study_transfer.py) links the public
pricing, order and statement interfaces. It measures the stock sleeve only.
A claim about the hedge would also require the option liability, premium,
funding, exercise policy and a loss measure for the combined book.

## How to use the readings

Start with the critical paths if reviewing an unfamiliar result. Check the
grid in T03, the forecast origin in T04 and the account in T10. For a deeper
study compare T06 with the Julia portfolio-choice economy and trace T07
through production and credit before using T08 for execution. T01, T02
and T09 show how the software preserves types, event order and evidence.
T05 asks what a price can establish about risk. An independent reader
should be able to derive the check, locate the implementation, explain
the counterexample and defend a change of assumptions. Automated tests
cover the calculations and counterexamples. Reader proficiency remains
an open empirical question.

Two extension exercises illustrate what to hold fixed.

* In T03, extending the asset grid from 81 to 121 nodes with the same
  initial spacing moved aggregate assets by about 1.12e−10. Mass at the
  ceiling was zero in both runs. Refining the original interval to 161
  points moved assets by more than 0.001. A slack upper bound alone does
  not establish adequate resolution.
* In T08, raising the deadline mark by ten cents increased the shortfall
  by 250 cents for A and zero for B. Only A had outstanding shares.
  Holding competing volume at two and increasing order latency from one
  to eight microseconds reduced the A fill from 30 to 18 shares. These
  are consequences of a particular queue and simulated arrival schedule.
