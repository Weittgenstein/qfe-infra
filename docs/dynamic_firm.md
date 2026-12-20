# CE16 · Investment, cash, loans and default

A low-productivity firm can finance investment today even when another
bad year would leave its creditors with a shortfall. In this four-year
synthetic example, lenders advance less than the discounted face amount
and shareholders later choose whether to operate or liquidate. The
firm sometimes saves cash despite the opportunity cost.

Use the [CE1 Julia environment](economics.md#ce1) and SciPy from the
risk or econometrics extra. Run from the source checkout.

```bash
.venv/bin/python examples/dynamic_firm.py
.venv/bin/python -m pytest -q tests/test_dynamic_firm.py
```

The [study](../src/qfe_infra/economics/dynamic_firm.py) writes a summary,
a convergence table and every reachable decision in each scenario tree.
Node 1 in year 0 is the root. In the stochastic case the children of node
n have numbers 2n and 2n + 1. Paths stop at liquidation. Units are real
consumption goods per firm with one normalized owner.

## Payment dates and seniority

The [Julia solver](../src/qfe_infra/economics/julia/dynamic_firm.jl)
works backward over capital K, cash M, debt due B and productivity z.
It starts with K = 0.5 and no cash or debt. Productivity starts low.
Each subsequent year, the chances of low (0.04) and high (1.45)
productivity are 15% and 85%, independent of history.

1. Observe z. On exit the estate is 0.28K + M. Lenders receive the lesser
   of B and the estate. Equity receives the remainder. Exit with a
   creditor shortfall counts as default. No operating income is earned.
2. If the firm operates it pays B in full. Gross cash profit is
   `zK − 0.14K² − 0.13`. Positive profit incurs a 10% tax with no loss
   offsets or interest tax shield.
3. Choose irreversible investment I, zero-interest savings M′ in {0, 0.25}
   and new face B′ in {0, 0.20, 0.45}. Installed capital next year is
   `K′ = 0.88K + I`. Lenders observe the full choice. Competitive,
   risk-neutral funding equals 0.95 times expected next-year repayment,
   conditional on that choice and the future exit policy.
4. Pay the owner after investment, adjustment costs, saving and a fee
   of 1% of face. A negative payment is an owner injection capped at
   0.05 per year. The owner and lenders both discount at 0.95.

```text
owner flow = M + operating profit − tax − B + loan proceeds
             − I − I² − M′ − 0.01 B′
continuation value = owner flow + 0.95 E[next equity value]
```

Liquidate on a tie. At the last operating date no new debt or saving is
available. The owner must still fund that year's cash deficit. Investment
is zero because one more unit costs at least one and returns only 0.95
in present value. Surviving firms receive the remaining capital at unit
value one year later. The last row's terminal column records this future
amount separately from the current owner flow.

## Checks and limitations

On 320 capital intervals over [0, 2.5], the firm borrows against 0.45
of face, invests 0.231875 initially and has equity value 1.481710.
Default probability over the tree is 16.9125%. Prohibiting cash retention
reduces value to 1.456417. Without loans the firm exits immediately for
0.14. These are counterfactuals at the same resolution. They measure the
value of specific discrete choices in this calibration.

Python builds a separate matrix of feasible actions. It adds the next
creditor's recovery to equity before discounting, computes the cash needed
under each loan price and compares every reached state with its optimal
value. A two-period test enumerates contingent plans. The audit rebuilds
the cash budget, seniority, loan prices and the unconditional discounted
sum of owner flows. The largest discrepancy was below 1e−14 against a
1e−10 tolerance. A 640-interval Python solve raised initial value by
0.001671 and left initial investment, borrowing and saving unchanged.
The cash and debt menus stay fixed. Convergence of individual default
boundaries between grid points remains untested.

To recover [CE9](investment.md), turn off exit, debt, cash, taxes, fixed
costs and issue fees, set productivity to 0.8 and operate for eight years.
Use equity ceilings of 0.05 and 2. Compare with CE9's continuous SciPy
primal solution and its duals. At each date, infer a financing multiplier
from the marginal continuation value only when the next grid investment
would breach the ceiling. The multiplier approximates the continuous
shadow value. At 5,120 intervals the largest absolute discrepancies were
0.000112 for initial value, 0.000468 for annual investment and 0.000759
for the financing multiplier. The first constrained multiplier was 0.35976
versus 0.35911 in CE9. The slack ceiling carried no premium.

These calculations use the existing Julia batch environment and an
independent Python reference. No additional Julia optimizer is required.
The funding discount is exogenous. CE17
examines household state prices in a separate unlevered economy.
