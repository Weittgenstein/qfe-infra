# CE22 · Household saving and retirement

How much does wealth inequality depend on a numerical ceiling, and how
does a borrowing constraint affect the market rate? The [stationary
solver](../src/qfe_infra/economics/heterogeneous.py) and [finite-life
problem](../src/qfe_infra/economics/lifecycle.py) answer different questions.
Both accept a finite transition matrix and CRRA preferences. The
[CE2 replication](economics.md#ce2) remains available for the original
two-income-state experiment.

Run the [synthetic study](../examples/heterogeneous.py) with the econometrics
extra from a checkout. No downloads or Julia process are required.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/heterogeneous.py
```

## Stationary incomplete markets

```python
from qfe_infra.economics.heterogeneous import Savings, aiyagari, huggett, rouwenhorst

risk = rouwenhorst(5, persistence=.9, log_sd=.35, transitory_sd=.1)
capital = aiyagari(risk, Savings(points=161))
bonds = huggett(risk, Savings(floor=-2.))
print(capital.rate, capital.assets, capital.quantile(.9), bonds.rate)
```

Use `Income(efficiency, transition)` for a custom irreducible Markov
chain with positive levels, unit stationary mean and one row per current
state. The example applies [Rouwenhorst discretization](https://www.karenkopecky.net/RouwenhorstPaperFinal.pdf)
to the persistent component of log income. Its unconditional standard
deviation is 0.35. Independent equiprobable log shocks of ±0.1 add transitory
risk, yielding ten states. The normalization preserves log dispersion.
Periods are years and quantities are goods.

A household observes assets a and efficiency z and chooses saving b.
Consumption is (1 + r)a + wz + transfer − b. The benchmark uses discount
factor 0.96 and risk aversion 2. [Endogenous grid iteration](https://python.quantecon.org/os_egm.html)
inverts the Euler equation for each future asset node. Interpolating the
saving policy in current resources implements the borrowing limit directly.
A lottery over adjacent nodes preserves the conditional mean of b. A sparse
linear system gives the stationary mass. The [tests](../tests/test_heterogeneous.py)
advance the mass with separate scatter operations and check the Euler
inequality by interpolating consumption for every successor before applying
marginal utility.

* In the [Aiyagari model](https://python.quantecon.org/aiyagari.html),
  competitive prices follow from output K^0.33 with unit labor and 6%
  depreciation. Households cannot borrow. Capital demand and mean assets
  must agree within 1e−7 goods, and consumption plus depreciation must
  exhaust output within the same tolerance.
* In the Huggett exchange economy a fixed bond supply replaces capital.
  Interest payments are funded with a uniform lump-sum tax. At zero net
  supply, unit mean income and a debt limit of two goods, the net rate was
  1.81265% and the asset residual was below 5e−12 goods. The two economies
  have different resources and borrowing rules.

Both closing routines require a sign-changing bracket and reject more than
1e−5 probability at the numerical ceiling. For alternative prices,
`stationary` returns diagnostics without enforcing market clearing. Check
both the maximum and the mass-weighted absolute Euler error. At either
bound only violations of the corresponding inequality count.

### Synthetic grid study

| Nodes | Ceiling | Capital | Rate | Median wealth | 90th percentile | Mean Euler error | Wall seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 81 | 80 | 6.75170 | 3.17925% | 5.00 | 15.31 | 9.94e−6 | 0.27 |
| 161 | 80 | 6.73816 | 3.19160% | 5.00 | 15.75 | 2.44e−6 | 0.54 |
| 321 | 80 | 6.73505 | 3.19445% | 5.00 | 15.53 | 6.17e−7 | 1.56 |
| 321 | 120 | 6.73556 | 3.19398% | 4.95 | 15.50 | 9.35e−7 | 1.50 |

These single-run timings use Python 3.12.3, NumPy 2.5.3 and SciPy 1.18.1
on the local Linux host with one BLAS thread. At 321 nodes, raising the
ceiling moved the rate by less than 0.05 basis points. It also changed the
spacing of the quadratic grid. The 90th percentile is less stable than the
mean. The largest nodewise Euler residual across all four runs was below
4.7e−4. Wealth quantiles are inverse empirical CDFs on the grid.

## Finite lives and two investable assets

The [age profile](../examples/heterogeneous.py) covers ages 25–89.
Households start with zero wealth, face labor risk until 65, then receive
a pension of half the average wage. Conditional survival is 0.997 while
working and 0.97 in retirement, with certain death after the last period.
The external estate receives realized savings upon death. There is no
bequest motive. Mean saving among survivors was 6.15 goods at age 64,
5.87 at 65 and zero at 89.

The Bellman recursion compares bond and fund allocations at each feasible
saving level. The bond earns 1% and the excess fund return is −12% or
20% with equal probabilities. Shares are 0, 0.5 or 1. The method excludes
any action that would leave the grid in a possible successor state.
[Exhaustive two-age tests](../tests/test_lifecycle.py) compare all actions
and check distributions and estate values. This finite menu and the
illustrative survival probabilities limit any inference about observed
retirement portfolios. Vary the asset grid, survival vector and risk
distribution before applying the model to another population.
