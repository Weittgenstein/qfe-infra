# Consumer substitution, participation and credit risk

CE26 tests three claims in separate synthetic economies. Do heterogeneous
tastes change which competitor benefits when a firm raises its price?
Does the firm's access to credit survive a finer investment grid?
Can the securities available to a household replicate a contingent claim?
The models extend [CE15](product_market.md), [CE16](dynamic_firm.md) and
[CE17](production_pricing.md). Their technologies, units and timing differ.

## Reproduce the experiments

Run from a source checkout with SciPy and pandas. The first command
uses known tastes. The second estimates demand using an optional local
installation of [PyBLP](https://pyblp.readthedocs.io/en/stable/) and
runs the two financing checks with the [CE1 Julia environment](economics.md#ce1).
Either flag works independently. The example makes no network requests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python examples/professional_io.py
.venv/bin/python examples/professional_io.py --with-pyblp --finance --intervals 80
.venv/bin/python -m pytest -q tests/test_professional_io.py
```

The [example](../examples/professional_io.py) records parameters,
source digests and runtime versions alongside separate CSV tables for
market observations, substitution, ownership, participation, loan menus
and state prices where applicable. The results below use Python 3.12.3,
NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, PyBLP 1.3.0 and Julia 1.13.0.

## What identifies heterogeneous tastes?

Each consumer chooses one product or the outside option with normalized
mean utility zero. For product j in market t the deterministic part of
individual utility is

```text
product effect[j] + quality shock[j,t] − α price[j,t] + σ taste[j] ν
```

Here ν is standard normal and independent of the extreme-value choice
shocks. Prices and marginal costs are in synthetic currency units per
item. The common price disutility α is 1.25. The random coefficient has
standard deviation σ = 0.65. Products P0 and P1 have positive loadings
on the taste factor. P2 and P3 have negative loadings.

The [generator and estimator](../src/qfe_infra/economics/mixed_demand.py)
follow the random-coefficient logit framework of
[Berry, Levinsohn and Pakes](https://www.nber.org/papers/w4264).
Each of 16 market pairs shares a vector of cost shifts. The second
member receives exactly the opposite unobserved quality shocks.
Bertrand prices respond to both. The shocks sum to zero conditional on
the product and the pair's cost vector, so the synthetic exclusion
restrictions hold exactly. Remove both truth columns before estimation.

```python
from qfe_infra.economics.mixed_demand import estimate_demand, paired_markets

observed = paired_markets().drop(columns=["truth_quality", "truth_cost"])
report, fitted, substitution = estimate_demand(
    observed, instruments=("cost_shift", "peer_shift", "other_shift"),
    exclusion="Opposite product quality innovations at each fixed cost vector.",
)
```

Supply one row per market and product. Use unique market and product
pairs, string product and firm identifiers, positive prices and shares,
a positive outside share, the observed taste loading and separate cost
instruments. The fit uses product fixed effects and
[one-step GMM](https://pyblp.readthedocs.io/en/stable/_api/pyblp.Problem.solve.html).
It rejects singular instruments, a partial price R² below the specified
floor (0.05 by default), failed optimization, implausible signs and a
dispersion estimate at either search bound of 0 and 3. The caller
supplies an economic argument for exclusion. Neither the software nor
a high first-stage R² establishes validity in an empirical application.

With logit probabilities p conditional on ν, write the integrated
market shares as s = E[p] and the mean utility derivative as
D = diag(s) − E[ppᵀ]. Python computes the price Jacobian −αD by
Gaussian quadrature. Holding observed shares fixed gives the derivative
of mean utilities with respect to σ as −D⁻¹ ∂s/∂σ. The estimator checks
the rank of the product effects, price and this derivative projected
onto the instrument space. A separate QR projection of mean utility
checks the price coefficient conditional on the fitted dispersion.
[Tests](../tests/test_professional_io.py) compare derivatives against
finite differences, adaptive integration and an independent inversion.

With seed 2601, 128 observations and three instruments the product-adjusted
price R² was 0.9621. The projected Jacobian's condition number was 53.48
at 25 quadrature nodes. Across four fits varying the number of nodes
(15 and 25), starting dispersion (0.20, 0.45 and 1.10) and instruments
(two and three), the maximum absolute errors in α and σ were below
1.2e−8. Recovered unit costs differed from the generator by less than
5e−8. Independent checks of the fitted shares, costs and diversion ratios
agreed with PyBLP within 8e−14. Exact pairing makes this a recovery
test. It supplies no sampling uncertainty for an actual industry.

## Prices, substitution and entry

Firm A owns P0 and P2, B owns P1 and C owns P3. A firm accounts for
the impact of a price change on all its products. For each owner f solve

```text
s[f] + J[f,f]ᵀ (price[f] − cost[f]) = 0
```

where J is the share Jacobian with respect to prices. The fit inverts
these equations for marginal costs. Counterfactuals solve the system
for prices and check the curvature of each firm's own profit at the
candidate equilibrium. At zero dispersion the largest difference in
price or share from the homogeneous logit solution was 5.4e−15 or less.
The mixed model's largest profit gradient in the two ownership scenarios
was below 8e−14. These are local checks. They cannot rule out another
solution or a profitable distant deviation.

In market zero, P0's own elasticity was −1.868. Of its marginal lost
sales, 20.81% went to P1, 12.08% to P2, 12.18% to P3 and 54.94% to
the outside option. Each row of the substitution table gives the
recipient's elasticity to the source's price. The diagonal diversion
entry measures switching to the outside option, following
[PyBLP's convention](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_diversion_ratios.html).
When A acquires P1 and all products stay active at unchanged unit costs,
equilibrium prices change as follows.

| Product | Original ownership | A owns P0, P1 and P2 |
| --- | ---: | ---: |
| P0 | 2.307 | 2.480 |
| P1 | 2.025 | 2.655 |
| P2 | 2.725 | 2.820 |
| P3 | 2.440 | 2.451 |

Under original ownership, incumbents A and B can exit and C can enter.
Inactive firms earn zero. Active firms pay fixed costs of 650, 1,200
and 650, respectively. C also pays 350 to enter. All firms decide
simultaneously before setting prices. For every possible active set
(up to eight firms), reprice its products and calculate each owner's
gain from unilaterally switching participation. At 7,000 potential
purchases only A operates. At 10,000 there are two pure equilibria,
A with B and A with C. At 16,000 all three operate. No equilibrium
selection rule or repeated entry process is assumed. Real applications
also need evidence on market size, product availability, ownership,
price setting, cost instruments and entry costs.

## Which loan prices are sensitive to the grid?

The [grid comparison](../src/qfe_infra/economics/finance_grid.py)
uses the four-year [CE16 loan contract](dynamic_firm.md#payment-dates-and-seniority).
The firm starts with 0.5 units of capital, low productivity, no cash
and no debt. Equity contributions cannot exceed 0.05 per year. The
lender advances 0.95 times expected repayment. On liquidation creditors
receive the smaller of face and cash plus the stipulated fraction of
capital. All quantities are in real consumption goods.

Refine each grid separately, then all three together. Double the number
of capital intervals from 80 to 160 on [0, 2.5]. Insert midpoints between
the cash choices of 0 and 0.25 and between adjacent face amounts of 0,
0.20 and 0.45. For each of 15 configurations Julia solves the dynamic
program and reports the entire initial loan schedule. Python solves the
finite problem independently, checks reachable decisions and compares
proceeds and both possible repayments at every proposed next state.
The largest discrepancy was below 7e−16.

| Capital recovery | Initial equity, base | Initial equity, joint | Largest unit loan price change | Common loans with a change in default |
| ---: | ---: | ---: | ---: | ---: |
| 15% | 1.441415 | 1.446679 | 0.750723 | 6 |
| 28% | 1.455304 | 1.478760 | 0.701516 | 4 |
| 45% | 1.475492 | 1.498407 | 0.637168 | 2 |

Compare all 324 common positive-face contracts from the initial low
regime. Only 11 satisfy the firm's investment and funding constraints.
None of those changed price or feasibility. At 28% recovery the largest
price move, from 0.124688 to 0.826203 per unit of face, occurs with
capital of 0.09375, face of 0.20 and zero cash. The fine solution repays
in full after high productivity. Irreversible investment requires next
capital of at least 0.44 at the root, excluding this contract.

Initial face stays at 0.45 on the 80 and 160 interval grids. At only 40
intervals with 15% recovery it is 0.20. Refining debt alone raises it to
0.45 and moves the probability of a creditor shortfall over the tree
from 6.075% to 16.9125%. These comparisons expose discretization
sensitivity. They do not establish a continuous-state error bound.

## Can the household trade the claim?

In the separate [CE17 economy](production_pricing.md), the household's
marginal utility prices a contingent payment at 0.050963. At each node
[`replicate_claim`](../src/qfe_infra/economics/production_pricing.py)
works backward from next-period payments and continuation costs using
only traded payoffs and quotes. A stock and a bond reproduce the claim
within 2e−16. Removing the stock leaves a largest absolute payoff
residual of 0.089771 in the first failed branch (node 2). The function
returns no replication price. This is an attainability test at the
original allocation. Solving for household choices after a change in
market completeness would require a new equilibrium.
