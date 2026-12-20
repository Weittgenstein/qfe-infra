# CE15 · Product demand, prices and entry

A $0.20 increase in A1's marginal cost reduces its owner's quarterly operating
profit from $6,961.40 to $6,113.66 across two synthetic regions. The rival
gains $202.10. The response includes changes in the prices and quantities
of all three goods.

Install the econometrics extra and use the [CE1 Julia setup](economics.md#ce1).
Run from the checkout. The optional comparison needs an independently
installed [PyBLP](https://github.com/jeffgortmaker/pyblp) (MIT).

```bash
.venv/bin/python examples/product_market.py
.venv/bin/python examples/product_market.py --with-pyblp
.venv/bin/python -m pytest -q tests/test_product_market.py
```

[Python](../src/qfe_infra/economics/product_market.py) generates the
observations, estimates demand and checks [Julia's](../src/qfe_infra/economics/julia/product_market.jl)
pricing and exit decisions. The report includes a summary, all observations
and product and issuer tables. All markets are synthetic. The code makes no
data requests.

## What identifies demand?

For a single good with quantity `8,000 p^(-2.5)`, the monopoly markup
as a fraction of price is 1/2.5. Raising unit cost from 2 to 2.2 and
taking the log change in quantity over the log change in price recovers
the signed elasticity of −2.5.

The second experiment uses the homogeneous logit benchmark in
[differentiated product demand](https://www.nber.org/papers/w4264).
Each consumer chooses one unit or the outside option. Firm A owns A1 and
A2. Firm B owns B1. Every market has the same products, but their costs
and unobserved qualities vary. For product j the observed log share ratio is

```text
log(s_j / s_outside) = product effect_j + taste shock_j − alpha * price_j.
```

The full factorial design crosses three independent binary quality shocks
with three binary input cost shifts in 64 markets. Price responds to
quality. Instrument price with the product's own input cost shift and
control for product effects. With the valid $0.30 shifter, OLS recovers
1.17946 and 2SLS recovers the true 1.25 to within 1e−10. Compare the
coefficient and first-stage partial R² with direct within-product sums.

The $0.0001 shifter falls below the design's partial R² floor of 0.05.
In the exclusion failure, the instrument also shifts utility by 0.12.
Its partial R² exceeds 0.96. Neither design supplies a structural coefficient
to the counterfactual. Exclusion is a property of the declared experiment.
A strong first stage alone cannot establish it. The exact balance here
does not provide sampling evidence about actual products.

## Pricing and aggregation

A separate static Bertrand market clears in each region and quarter.
Prices and marginal costs are USD per unit. For a firm's products the
logit first-order conditions imply the common absolute markup
`1 / (alpha * (1 − firm share))`. Julia iterates on this equation.
Python solves the full ownership-weighted first-order conditions and
checks the share Jacobian by finite differences. The local effect of A1
cost on all prices comes from differentiating the equilibrium equations.
Symmetric $0.0001 perturbations agreed within 1.3e−10 in the reference run.

```python
from qfe_infra.economics.product_market import bertrand

market = bertrand([2.1, 1.8, 1.95], [1.1, 1.3, 1.2], ["A", "A", "B"], 1.25)
units = 12_000 * market["share"]
owner_a_contribution = units[:2] @ market["markup"][:2]
```

The accounting example assigns markets 5 and 54 to North and South
in 2025Q1 with 12,000 and 8,000 potential purchases. Sum unit margin
times volume across products and regions, then deduct one quarterly
fixed cost per owner ($1,500 for A and $900 for B). Taxes, financing
and reinvestment lie outside this operating result. The local comparison
with PyBLP 1.3.0 checked the price coefficient, marginal costs and
[population-normalized profits](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_profits.html)
before aggregation. The maximum absolute discrepancy was below 5e−14.
See [Conlon and Gortmaker](https://doi.org/10.1111/1756-2171.12352)
for estimation practice.

## A separate entry decision

At date zero one prospective entrant can pay a sunk cost. Existing
competitors do not respond. Each year it may exit permanently before
operating, with zero salvage. Profit arrives at year-end. With discount
factor 0.95, the present value of 100, 80 and 50 is 210.06875.
Replacing 80 with −80 makes exit optimal after the first year and reduces
the entry threshold to 95. Backward induction agrees with enumerating
all possible operating durations. At equality the entrant stays out.
This finite exercise supplies an entry benchmark, with no estimation of
entry costs or strategic transitions.
