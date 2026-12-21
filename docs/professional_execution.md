# Phase 50 · From a parent order to trading costs

How much exposure to future price changes can a trader shed by paying
more for immediacy? The [offline experiment](../examples/professional_execution.py)
uses three separate sources of evidence. Queue intensities come from assumed
counts and exposures. Parent orders are simulated. The optional [TAQ
archive](taq_spreads.md) supplies retrospective intraday summaries only.

```bash
.venv/bin/python examples/professional_execution.py
.venv/bin/python examples/professional_execution.py --taq "$PAIRED_ARCHIVE"
```

Use SciPy for queue probabilities and schedules. For the second run set
`PAIRED_ARCHIVE` to the directory containing the verified trades, NBBO,
pairing table and summary. This requires the research extra. No data is
downloaded. [Tests](../tests/test_professional_execution.py) use synthetic
records.

## Queue exposure

[QueueRates](../src/qfe_infra/microstructure/execution.py) models a resting
order at a fixed price with unit lots and FIFO priority. It is a restricted
continuous-time Markov model in the spirit of [Cont, Stoikov and
Talreja](https://doi.org/10.1287/opre.1090.0780). At n lots ahead,
depletion has rate λ + nδ. Once at the front, fills arrive at rate λ.
An independent price move with intensity μ stops execution, retaining
partial fills. The horizon ends any remaining exposure. A sparse matrix
exponential gives the distribution over filled lots.

Fit λ and μ from event counts per observed second and δ from known
cancellations ahead per lot-second at risk. Include censored exposure.
Rates of 2, 0.1 and 0.3 respectively give probabilities 0.33525, 0.14897
and 0.51578 for zero, one and two fills in three seconds with five lots
ahead. Check against Poisson counts without moves or cancellations and
a two-hazard race at the front. This assumes homogeneous intensities,
no hidden priority and no cancellation of the trader's own order.

## Conditional impact and scheduling

`fit_impact` regresses signed adverse slippage in bp net of half spread
on participation with zero intercept. Input participation is a fraction
of forecast volume. Supply one completed row per order and a joint
availability timestamp. The fit drops records unavailable at the cutoff.
Resampling entire sessions preserves within-session dependence under an
assumption of independent sessions. Endogenous urgency or a poor benchmark
can bias this relationship.

The synthetic data use 60 weekdays, ten orders per day and a slope of 24
bp per unit participation. The 2022-04-01 UTC cutoff gives 24.7845 bp
and a 999-draw percentile interval of 24.0008 to 25.6057. This interval
narrowly misses the generating value. A single interval has limited
evidential value.

The [execution schedule](../src/qfe_infra/microstructure/execution.py)
chooses nonnegative fractions x summing to one under volume caps. In bucket
i, half spread h, forecast volume V and parent quantity Q give a contribution
x(h + slope × Qx/V) in bp. Independent price increments contribute variance
equal to their squared volatility times squared remaining fraction after
each trade. The solver minimizes friction plus risk aversion times variance.
It removes the common spread and scales the objective before calling SLSQP.
A linear system refines trades away from their bounds using the quadratic
curvature and the total quantity constraint. An independent calculation
sums future trades to recover inventory. It prices the best feasible
reallocation at current marginal costs by filling the cheapest buckets
first. The resulting gap must be below 1e−5 bp in absolute value on the
original scale. Flat spreads and zero risk reproduce proportional volume
trading.

| Risk aversion per bp | Children for 200 shares | Friction, bp | Timing variance, bp² | Conditional quantity at 3.2 bp |
| ---: | --- | ---: | ---: | ---: |
| 0 | 68.75, 97.16, 34.09 | 3.117 | 45.969 | 212.81 (205.98–219.75) |
| 0.03 | 111.64, 75.98, 12.38 | 3.422 | 19.902 | 176.88 (171.21–182.66) |

The continuous schedules assume complete execution with a 12% cap and
fixed exogenous volumes. The quantity calculation keeps the chosen fractions
fixed and propagates slope uncertainty alone. It requires positive slopes
in every draw. A borrower must separately supply a dated locate limit.
These numbers give scenario limits only. They exclude volume uncertainty,
lot rounding, permanent impact, selection effects and failed fills.

`shortfall` accepts a signed side, exact decimal marks, one timestamped
receipt per fill and a common deadline. It reconciles delay to arrival,
subsequent midpoint movement, execution relative to midpoint, fees and the
opportunity cost of residual shares to paper P&L less actual marked P&L.
A duplicate receipt, overfill or fill outside the window invalidates the
account. This decomposition cannot identify the trader's causal impact.

## When the inventory penalty dominates

Consider 100 shares in three equal buckets, each with volume 500, half
spread 1 bp and increment volatility 30 bp. At 10% participation, impact
slope 25 and risk aversion 0.05 per bp, the first trade hits the 50-share
cap. Equal marginal costs put the remaining trades in a 10 to 1 ratio.
The unscaled solver failed on this feasible input. The revised solver
returns 50, 45.454545 and 4.545455 shares, with a gap below 1e−12 bp.

On SciPy 1.18.1, a separate stress check used 100 synthetic orders per
combination of 2, 5, 13, 26 or 39 buckets and maximum volatility of 15,
30, 90 or 180 bp. For each combination restart NumPy's default generator
at seed 50. With n buckets, draw independent uniforms in order for volumes
on [1000/n, 10000/n], half spreads on [0.2, 4], volatilities on [1, maximum],
risk aversion on [0, 0.1] and slope on [5, 60]. Keep parent size at 100
and the participation cap at 10%. At 13 buckets and a 90 bp maximum,
the earlier implementation rejected 73 of 100 orders. All 2,000 revised
schedules passed the feasibility and marginal cost tests. The largest
absolute gap was below 1e−9 bp. This finite check leaves extreme scales
and very long schedules untested. The dense refinement grows quadratically
in memory with the number of free trades.

## Historical scope

On the local 2026-07-01 sample, [the audited reader](../src/qfe_infra/microstructure/spreads.py)
verified 25 symbol groups. Twenty supplied 205,411 eligible immediate prints.
Equal weighting of these 20 symbols gives mean volume shares of 26.92%
in the first half hour and 28.73% in the last. The five-minute screen
retained 120,544 prints. The mean product of adjacent inferred signs within
the same symbol and half hour was 0.6703, weighting each adjacent pair
equally. This statistic includes sign imbalance.

The [filter definitions](taq_spreads.md) use the SIP clock and ex-post
correction matching. Midpoint trades can contribute volume. Signed markouts
also require a valid subsequent quote. A single partial security sample
lacks parent orders, actual queue priority, locates and true aggressor
labels. None of the preceding synthetic estimates uses that day's volume,
markouts or signs.
