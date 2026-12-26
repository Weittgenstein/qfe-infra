# CE28 · How much of a policy response travels with a calibration?

An economy with different liquid and locked balances can have a different
response to the same policy innovation. The [study](../examples/calibration_transfer.py)
changes two balance targets and a pension release rule in [CE24](heterogeneous_policy.md).
It holds the log **rule innovation** fixed at 0.0025 on impact, halving each
quarter for eight quarters. Equilibrium nominal rates may differ. To design
a common realized rate experiment, [solve for the shock](policy_experiment.md)
in each economy and state the target convention.

## Run the transfer

Use the econometrics extra. With no arguments the entire study is synthetic.
For a mixed study supply the [locally built US edition](us_editions.md)
and its separately held digest file. The project accepts an optional
`--save` path for a new user-owned L3 edition.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python examples/calibration_transfer.py
.venv/bin/python examples/calibration_transfer.py --parent "$records/us_hank.json" \
  --pins "$pins" --as-of "$as_of"
```

Choose an as-of time after receipt of both the parent and all changes.
[The implementation](../src/qfe_infra/economics/calibration_transfer.py)
checks the parent digest, availability, units, annual-to-quarterly rate
conversion and a new solution for its steady discount factor. It records
the parent identity and assumptions alongside each changed input's source,
method, economic mapping, availability and attribution group. The quarterly
yield follows from the annual gross return. The discount factor clears the
liquid market. An analyst may replace assumptions, theory restrictions,
estimated parameters, measurements or calibration targets, but must defend
the interpretation and date of each input.

## Map stocks and solve the receiving economy

The cross section has one row per household **within a wave**, with
comparable weights, annual income and two distinct asset stocks. Use one
quarter of weighted annual income as a proxy for steady quarterly output.
To express a stock S in quarterly units use
4 ΣwS / ΣwY, with Y in annual units. This is a ratio of weighted totals.
No household transition or income persistence follows from repeated local
identifiers. Survey design, multiply imputed files, replicate weights and
statutory definitions belong upstream. The [US input study](calibration_inputs.md)
shows a separate implementation for SCF sampling uncertainty.

The alternative institution maps liquid assets to debt B and mandatory
locked accounts to H. It releases 6% of the locked balance each quarter.
Income persistence, dispersion, utility curvature and the monetary reaction
coefficients are inherited. These are explicit conditional assumptions,
including when the donor is the United States. A survey of the receiving
population could invalidate the income process or pension mapping.

Holding the original discount factor fixed, solve the new stationary
household block and measure excess assets A − B. With aggregate output
one, stationary saving equals inherited assets and the budget implies
C + G − 1 = r (A − B). A small goods residual at low rates can conceal
large portfolio imbalances. Refit patience at the common rate in **each**
scenario before interpreting a policy path. Infeasible household budgets,
a missing clearing root or a binding numerical ceiling can invalidate
the comparison.

## What belongs to each change?

Let v(S) denote the impact consumption change when just the groups in S
have switched. Use the same economic normalization and horizon in every
solve. Forward and reverse contributions are successive differences.
The contribution of group j averaged over every ordering is

```text
Σ over S excluding j   [v(S ∪ {j}) − v(S)] / [n choose(n−1, |S|)].
```

Here n multiplies the binomial coefficient. Of the n! orderings, exactly
|S|! (n−1−|S|)! place S before j and the rest after it. Evaluating each
subset once takes 2^n solves. The [decomposition](../src/qfe_infra/economics/calibration_transfer.py)
allows one through eight groups. Put jointly constrained inputs in the same
group. The interaction remainder subtracts the sum of standalone changes from
the joint change. Order averages allocate interactions by convention, with no
causal interpretation. [Tests](../tests/test_calibration_transfer.py)
compare the subset weights with direct enumeration of all 24 four-group
orders and check the fitted equilibria and the timing of input evidence.

## Two conditional comparisons

Both runs use the same synthetic receiving balances and payout assumption.
The second uses the local US HANK 1.0 reference available on 21 December
2026 at 05:44 UTC. Neither run is an empirical estimate for a second country.

| Check | Synthetic donor | US L2 donor |
| --- | ---: | ---: |
| Fixed-patience excess liquid demand | −0.425411 | 1.182767 |
| Parent discount factor | 0.979077 | 0.964105 |
| Refit discount factor | 0.981551 | 0.957180 |
| Joint change in impact consumption response | −3.54833e−5 | 1.17895e−4 |
| Interaction remainder | −1.55330e−5 | −2.44332e−4 |
| Liquid target first | 1.56218e−6 | 1.17176e−4 |
| Liquid target last | −9.45935e−7 | 1.46750e−4 |

Discount factors are dimensionless. Stocks and consumption changes use
steady quarterly output as the unit. In the synthetic run the
liquid contribution switches sign between the two paths. All three allocations
reconciled to the joint difference within 1e−12 in both studies. This checks
arithmetic. Sensitivity to the donor, equilibrium closure and unmeasured
institutional differences remains material.
