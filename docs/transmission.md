# Households, product markets and corporate value

When financing becomes more expensive, some households keep a durable
good for longer. Others switch to a cheaper substitute. An investor needs
to know which firm loses orders and whether its capacity, inventories or
access to funds amplify the effect.

[CE19–CE21](roadmap.md) provide [public Python functions](../src/quant_engine/economics/transmission.py)
for conditional experiments. The researcher supplies product characteristics,
customer composition, the financing convention and the mapping into a
particular firm's accounts. Different studies can use different industries.
The [reference experiment](../examples/transmission.py) uses fictitious
durables. Its three-year cash flows have no terminal value.

## Reproduction

The default path needs only base Python dependencies. The optional Julia
run also solves a household economy and a pricing game. Follow the
[Julia setup](economics.md#ce1) first. The third command reuses a local
[HANK snapshot](reference_models.md) without starting Julia.

```bash
.venv/bin/python -m examples.transmission
.venv/bin/python -m examples.transmission --julia
.venv/bin/python -m examples.transmission --hank "$MODEL" --as-of "$CUTOFF"
.venv/bin/python -m pytest -q tests/test_transmission.py
```

Each run writes a fresh `summary.json` under `outputs/transmission`.
`$MODEL` is a checked two-asset HANK `model.json` and `$CUTOFF` must
include a timezone. The [tests](../tests/test_transmission.py) include
a SciPy comparison to the [CE15](product_market.md) homogeneous limit.

## CE19 · Demand and household finance

For household type $h$, `demand` uses utility $q_j-\alpha_h p_j$ for
eligible product $j$ and $u_{h0}$ for retaining the existing good. Given
these utilities, logit probabilities include an outside choice. Feasibility
is an explicit Boolean household by product matrix. Normalize the
nonnegative type masses $w_h$ and let $s_h$ denote the vector of
conditional purchase probabilities. The market shares and price Jacobian are

$$
s=\sum_h w_h s_h, \qquad
D_p s=\sum_h w_h\alpha_h(s_hs_h^\top-\operatorname{diag}(s_h)).
$$

The derivative holds eligibility fixed. Recompute the actual choice set
across a borrowing threshold. An excluded product has no elasticity estimate
when its share is zero. `recover_sensitivity` inverts type-level log odds
given the utility levels and prices. It detects inconsistent restrictions
and leaves a fully excluded type unidentified. These conditions make
sense in a recovery experiment. Real aggregates, unobserved quality and
endogenous prices require a separate identification strategy.
`competing_prices` solves the multiproduct Bertrand first-order conditions
with SciPy least squares. Check deviations before interpreting a stationary
point as a local optimum. The procedure does not certify global uniqueness.

`financed_demand` requires enough liquid resources for the down payment
and enough periodic payment capacity for the amortizing balance. The
synthetic annual experiment uses three goods priced at 120, 150 and 180
currency units, 15% down and six equal payments. When the effective loan
rate rises from 2% to 8%, the cheapest product's share rises from 38.55%
to 43.49% even as the total purchase share falls from 79.83% to 63.21%.
The middle product falls from 31.12% to 9.56%. A separate discounted sum
of loan payments plus the deposit recovers each price within 2.85e-14
currency units against 1e-10.

### Conditional HANK link

`household_market` is a separate one-way experiment. The CE5 period and
consumption good serve as the units. Give equal weight to each young type.
Use the steady bond position as liquid resources and a fraction of
contemporaneous consumption after the innovation as the debt-service limit.
Scale each price coefficient by the ratio of new to steady consumption
raised to a chosen elasticity. Its default is zero. The example uses −1,
a 45% service limit and a 10% down payment. Existing production, credit
and equilibrium choices are held fixed in HANK. The model does not feed
durable purchases back into household saving or project mortgage defaults.

With the eight-type benchmark, the probability of keeping the old good
moves from 0.372815 to 0.372817 after a 0.0001 log policy innovation of
persistence 0.5. Adding a separate loan-rate change from 2% to 8% raises
retention to 0.399228. The loan change is a stress assumption. With the
16-rank SCF income profile and the same assumed credit rules, the three
probabilities were 0.487588, 0.487590 and 0.529437. These are simulated
responses conditional on the calibration.

## CE20 · Financing, production and competition

`operations` takes a deterministic sequence of conditional orders, prices
and unit costs. `markov_operations` takes a menu of prices and quantities
in each demand regime and a transition matrix. Regime, cash, installed
capacity and inventory are observed before each decision. Firms choose
a menu entry, integer production up to capacity and optionally a unit
of capacity available next period. Unsatisfied demand expires. The firm
can instead liquidate all opening inventory at an optional per-unit value
and permanently close. There is no automatic terminal recovery.

Outlays $A$ include new production, overhead and capacity investment.
Against opening cash $C$, the firm draws $B=\max(0,A-C)$ up to the credit
limit before collecting sales. The period ends with inventory $I'$ and
cash

$$
C'=C+B-A+\text{sales}-(1+i)B-hI'.
$$

Require $C'\geq0$. Maximize the expected sum of discounted period-end
increments $C'-C$. `cashflow` includes borrowing costs. A project valuing
unlevered cash flows should separate financing from operations or use
a debt-free case. Cash is carried forward for feasibility and never added
again to the objective. The recursion and forward account of the reachable
policy must agree within $10^{-9}\max(1,|PV|)$. These are exact small
integer problems. Large inventories or long stochastic scenario trees
can require substantial memory. The [dynamic firm](dynamic_firm.md)
benchmark separately models default and competitive loan pricing.

The synthetic three-period Markov firm starts in the high regime with
cash of 3 and two units of capacity. With credit limits of 0, 2 and 6,
values are 22.6803, 27.4915 and 30.9712 currency units. Initial output
rises from one unit to two. Only the largest line funds both units and
one unit of expansion at the first decision. The tests also enumerate
every production and investment sequence in a separate deterministic
case and check a two-period expansion threshold by hand.

### Dynamic pricing and entry

The optional [Julia game](../src/quant_engine/economics/julia/industry_game.jl)
follows two single-product firms over four periods. Each simultaneously
chooses absence or one of three posted prices. Production fills demand.
Active firms pay a fixed cost and entrants also pay a sunk fee. A firm
can exit and later pay to re-enter. The public state comprises both
incumbency indicators and a persistent market size. This isolates strategic
pricing and entry from the separate inventory and credit experiment.

Backward induction checks all 16 action pairs in each of 32 subgames.
Among pure equilibria it takes the first lexicographic pair. The solve
fails if any subgame lacks one. The [Python verifier](../src/quant_engine/economics/industry_game.py)
rebuilds demand with CE19, checks every unilateral deviation, and
reconstructs firm values by summing the eight possible future regime paths
from the low state. No subgame had multiple pure equilibria in this case.
In period one only firm A enters at low demand and charges 1.95.
At high demand both enter at 1.80 and 1.85. With no incumbents in the
last low-demand period, neither enters. The largest profitable deviation
was zero. Bellman and forward valuation errors were below 1.4e-15
currency units against 1e-10.

## CE21 · Cash flows and discount news

`attribute` accepts two regimes by scenario by payment date, or two
deterministic paths. All payments occur at period end. The same relative
scenario weights apply before and after the change. Each path uses its
own effective rates. For each ordering of the cash-flow and discount-rate
changes, update one channel at a time and average its marginal contribution
over all orderings. Supplying a risk-free curve further separates the rate
change from the change in the additive premium. Every intermediate gross
rate must remain positive. This symmetric attribution measures conditional
repricing. It cannot establish that a monetary shock caused either change.

In the annual durable exercise, round market shares times 36 or 48
potential purchases into unit orders for the middle product. Give these
paths probabilities 0.4 and 0.6. The debt-free producer has one opening
unit, capacity of 16, and costs of 108, 110 and 112. Required returns rise
from 6% to 9.5%, including a separate risk-free assumption of 2% to 5%.
Value falls from 1,537.40 to 521.40 currency units. The components are
−955.69 from cash flows, −51.64 from the risk-free curve and −8.67 from
the premium. Backward discounting checks both endpoints within 1e-9.

`claim_values` prices the same annual FCFF paths with a supplied positive
**cumulative** stochastic discount factor $M_{0,t}$ under physical scenario
weights. Per payment, the kernel price equals the mean payment times
the bond price plus its covariance with the kernel. Supply state-specific
tax shields whenever [Phase 32](corporate_valuation.md) implies a shield.
Their means must agree with the leverage schedule. WACC and APV use
the same annual debt reset convention. The kernel assessment reports a
gap when the supplied risk prices differ from that convention.

At constant 6% discounting, the three methods agree within 1e-9 in the
debt-free example. A hypothetical consumption kernel with discount
factor 0.97, risk aversion 2 and consumption growth of −2% or +6% per
year values the same baseline payments at 1,452.69. Both the bond
curve and the risk adjustment can differ. The gap has no automatic
interpretation as an expected return.

The local checks used Python 3.12.3, NumPy 2.5.3, SciPy 1.18.1, Julia
1.13.0 and JSON.jl 1.12.2. These results use synthetic markets and
separately identified input assumptions. No historical asset returns
were used to validate a trading rule.
