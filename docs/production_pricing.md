# CE17 · Production, household consumption and state prices

How much would a household pay for a claim that pays only when a firm's
distribution exceeds 0.65 in year 2? In a small synthetic production
economy the date-zero price is 0.050963. A dynamic portfolio of stock
and one-period bonds reproduces the payoff in every state.

Run with the [Julia batch environment](economics.md#ce1) and SciPy from
the risk or econometrics extra. The default study and a different strike
can run from the checkout.

```bash
.venv/bin/python examples/production_pricing.py
.venv/bin/python examples/production_pricing.py --strike 1
.venv/bin/python -m pytest -q tests/test_production_pricing.py
```

The summary contains parameters, software versions, source hashes and
validation errors. In `equilibria.csv`, each node has a parent, year and
unconditional probability. The incoming stochastic discount factor (SDF)
is one at the root. The zero entries in the last year's price columns mark
expiration. Payments and prices use real consumption goods.

## Timing and technology

One representative household owns the firm's single share. It supplies
fresh equity whenever the net distribution is negative. There are no taxes,
debt, issuance costs or cash balances. The firm uses the production
function and adjustment costs of [CE16](dynamic_firm.md) with no fixed
costs. This experiment has a shorter horizon and different productivity
and financing assumptions.

The firm starts with half a unit of capital. Productivity is 0.9 at date
zero. In the risky economy, next year's productivity is 0.65 or 1.25
with probabilities 0.45 and 0.55. Year 2 has the same two possible values.
The high-state probability is 0.35 after low productivity and 0.75 after
high productivity. The household receives an endowment of three goods
at each operating date and 3.8 at liquidation.

```text
D(t) = z(t) K(t) − 0.14 K(t)² − I(t) − I(t)²
K(t+1) = 0.88 K(t) + I(t)
C(t) = endowment(t) + D(t)
```

Investment at dates 0 and 1 depends only on information at the node.
Year 2 investment is zero. The unit cost of new capital exceeds the
state price of its year 3 salvage in every successor branch. The owner
receives the remaining capital as the final distribution at date 3.

## Decentralized choices and independent checks

The household has CRRA utility with risk aversion 2 and annual discount
factor 0.95. The firm takes state prices as given. For an edge from
parent i to child j, the SDF is `0.95 (C_i / C_j)²`. Multiply by the
conditional transition probability to get the one-step state price.
Their sum prices a bond paying one good next year. The stock price
excludes the current distribution.

[Julia](../src/qfe_infra/economics/julia/production_pricing.jl)
solves three investment equations jointly with the household SDF.
Each equates the marginal cost of investment to the discounted marginal
value of next period's capital. The call on year 2 distributions enters
only after the market clears.

[Python](../src/qfe_infra/economics/production_pricing.py)
computes date-zero state prices from path probabilities and marginal
utilities. At fixed prices it solves the firm's concave quadratic problem
and recovers consumption demand from lifetime wealth. At each binary
branch of the risky economy, the portfolio delivering the household's
next financial wealth holds one share and zero bonds. The unused claim
is in zero net supply. At deterministic branches there are multiple
equivalent portfolios. Holding the share and no bonds clears the market.

A separate SciPy optimization maximizes expected utility over feasible
investment plans. Investment differed from Julia by less than 1.7e−7
against a 1e−6 tolerance. Resource, pricing, market clearing and
replication errors were below 1e−12 against a 1e−9 tolerance. Raising the
strike to one extinguishes all call payoffs and leaves the allocation
and primary asset prices unchanged.

## When a constant rate works

The deterministic control sets productivity to 0.9 and chooses
endowments to support consumption of three goods at every date. With
zero inflation, no leverage and no risk, equity and the risk-free bond
have the same required return. The [Phase 32 functions](../src/qfe_infra/corporate/valuation.py)
give WACC = 1/0.95 − 1. Discount years 1 through 3 once each and add
the year-zero net payment separately.

| Economy | Investment at 0 | Net payment at 0 | Ex-distribution stock | Cum-distribution value | Held-out claim |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat consumption | 0.400614 | −0.146105 | 1.757490 | 1.611385 | 0.064902 |
| Productivity risk | 0.213404 | 0.156055 | 1.031956 | 1.188011 | 0.050963 |

The deterministic DCF and state-price values agreed within 3e−16.
With risk, state prices vary with consumption and the comparison reports
no constant WACC. Endowments differ across economies, so their value
gap does not isolate a risk premium. Replication checks pricing inside
the model. There is no evidence here on the price of a listed security.
