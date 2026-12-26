# CE27 · Which rate moved by 25 basis points?

A rule innovation, an equilibrium nominal yield and a realized real return
describe different interventions. The [CE24 economy](heterogeneous_policy.md)
has one liquid saving choice, locked pension balances and an evolving law of
income and wealth. Use [CE5](economics.md#ce5) for portfolio choice and stock
repricing. A CE5 model period has no automatic quarterly mapping.

## Experiment

Copy the [standalone study](../examples/policy_experiment.py) outside the
checkout and run it with the econometrics extra, or from the source tree run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python examples/policy_experiment.py
```

The experiment changes a **quarterly** posted nominal yield on impact,
holding government purchases at steady state. It assumes aggregate perfect
foresight and an announcement at date zero. Relative to the no-news
equilibrium, the rule innovation is a scalar amplitude a times a fixed
shape s. With gross nominal yield I, the price block implies

```text
π[t] = κ Σ(j=t,...,T−1) βp^(j−t) log Y[j]
I[t] = (1+r) exp(φπ π[t] + φy log Y[t] + a s[t]).
```

For a given amplitude the household problem and liquid market clearing
determine the output path. Solve for a such that the quoted change in I
at date t equals the requested number of basis points. The period is
zero-based. With stationary gross rate B = 1+r, choose the convention explicitly.

| Convention | Change in basis points |
| --- | --- |
| `quarterly` | 10,000 (I − B) |
| `annual_simple` | 40,000 (I − B) |
| `annual_effective` | 10,000 (I⁴ − B⁴) |

The annual conventions quote a single quarter's yield. Compounding the
next four realized returns would define another experiment.

[The inverse](../src/qfe_infra/economics/policy_experiment.py) screens a
user-supplied amplitude bracket for monotone sample responses, then uses
SciPy's bracketed Brent method. An unbracketed target or a sampled reversal
requires a different design. Finite probes cannot rule out folds between
nodes or establish global uniqueness. CE24's feasibility, grid truncation
and clearing checks still apply. The final level solve must achieve the
requested yield within the stated tolerance. A discounted sum checks the
recursive price equations and the goods account checks aggregate consumption.
These checks share the solved output path. They give no independent proof
of household optimality. Inspect the nonlinear solver status alongside its
residuals, especially at zero shocks where the solver can report stagnation.

## What changes across groups?

Rank beginning-of-quarter balances by liquid assets alone or by liquid
and locked assets at par. At a quantile cut through a wealth atom, allocate
its mass proportionally, preserving its income and pension composition.
For each group g and each scenario the mean is

```text
C[g,t] = Σ(a,h,z) μ[g,t](a,h,z) c[t](a,h,z) / weight[g].
```

With `initial` groups propagate the initial subdistribution with each
scenario's saving lottery and pension-income transition. The no-news
population is stationary, yet **an initial subgroup need not be stationary**.
Using its initial mean at all dates would confound mobility with policy.
With `current` groups split each scenario's contemporaneous distribution
anew. Composition effects then enter the comparison. In both cases the
weighted changes must reconcile to aggregate consumption within 1e−8
steady quarterly output units. [Tests](../tests/test_policy_experiment.py)
also compute second-quarter consumption by pulling future consumption back
to off-grid savings. This gives a second calculation of the cohort mean.

Each ranking conditions on **one** scalar. Splitting a mass of identical liquid
balances into finer quantiles preserves the same pension composition in each
part. To condition jointly on two balances, define the joint cells and their
population weights in the study. Propagate each initial cell under both
scenarios and check that the cells still sum to the full distribution.
The ranking routine does not perform this extension.

## Synthetic checks and precision

The study sets s[t] = 0.5^t. On the 81 × 5 grid over 12 quarters, an
innovation of 0.0025 produced a 19.081914 bp change. A single proportional
adjustment yielded 25.000684 bp, outside the 1e−6 bp tolerance. The solved
amplitude was 0.0032752632. Consumption in the lowest initial wealth quintile
fell by 0.002036 units on impact and 0.002794 in the following quarter.
Re-ranking gives a second-quarter fall of 0.002817 units.

Repeat with `study(points, pension_nodes, periods)`. Each target cleared
within 1e−6 bp. The output errors compare the realized change with the
sequence-space derivative applied to the same innovation, across all dates.

| Liquid × pension | Quarters | Impact output change | Max error at a = 1e−5 | Max error at fitted a | Terminal L1 distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 81 × 5 | 12 | −0.002445 | 2.04e−11 | 6.17e−6 | 0.00944 |
| 161 × 5 | 12 | −0.002441 | 2.09e−11 | 2.67e−6 | 0.01410 |
| 81 × 9 | 12 | −0.002443 | 2.30e−11 | 4.66e−6 | 0.01040 |
| 81 × 5 | 24 | −0.002428 | 2.34e−11 | 6.36e−6 | 0.00256 |

Solving a scalar target accurately still leaves grid, horizon, regime
and specification uncertainty. These are conditional responses in a
synthetic economy. They do not identify an empirical central bank effect.
