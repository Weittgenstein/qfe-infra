# Phase 31 · Quarterly operating cash flow

Run both studies from a checkout with the econometrics and ML extras.
The first creates a synthetic product market. The second reads five
[archived Company Facts histories](issuer_accounts.md#historical-coverage)
from the local data directory. Neither command fetches data.

```bash
.venv/bin/python -m examples.issuer_forecast
.venv/bin/python -m examples.issuer_forecast --archive market_data --as-of 2026-01-01T00:00Z
```

Each run writes separate forecasts, realized targets, exclusions and
a summary under a new directory. The summary includes package versions
and the statement digest. Each linked forecast includes its dated plan.
Join the first two files by issuer, horizon and
target fiscal ordinal (four times fiscal year plus quarter less one).
All cash amounts are nominal USD. The target is **one quarter** of
operating cash flow (CFO), one or four fiscal quarters ahead.

## What the forecaster knows

[Replay](../src/quant_engine/corporate/forecast.py) advances on availability,
including simultaneous disclosures as a group. A new latest quarter creates
one origin. A delayed older quarter cannot create a fresh forecast of a
known outcome. Inputs use the latest published versions then visible.
The label is the first version observed by the feed, even when it omits
CFO. A late correction can affect new features. It cannot replace an old
feature vector or training label. A changed target receives a separate
paired first versus latest score. This convention needs a complete delivery
history to represent actual first publications.

The five-quarter input window requires positive revenue and observed CFO
throughout. For each issuer and horizon, let S be sales in the target
quarter one year earlier and G be current sales divided by sales one year
earlier. The direct forecasts are

- CFO in the target quarter a year earlier.
- S times G times the trailing four-quarter CFO margin (ratio of sums).
- An expanding [statsmodels OLS](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html)
  fit to target CFO divided by S using an intercept, seasonal CFO divided
  by S, the trailing margin and G. A separate NumPy least-squares fit
  checks the prediction. The report includes design rank. A minimum-norm
  fit on collinear inputs cannot identify separate effects.
- A [regression tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
  on the same inputs with depth capped at three, at least two observations
  per leaf and seed 42.

Fitting starts after six labels mature at or before the origin. The point
score uses only common first releases across all requested methods. A
positive signed error means overprediction. Each method uses its own earlier
absolute forecast errors divided by S for an empirical 80% band. With n
mature errors, take order statistic ceil(0.8 × (n + 1)), scale it by
today's S and add and subtract it from the forecast. Withhold the band if
the rank exceeds n. Compare coverage alongside its denominator. The errors
can be serially dependent, so nominal coverage carries no guarantee.

## Linked statements and competition

[The example](../examples/issuer_forecast.py) simulates 48 quarters with
seed 31. [CE15](product_market.md) sets prices for two products of firm A
and one of firm B. B faces independent quality and cost innovations with
standard deviations 0.17 and 0.08. Both deviations persist at 0.65.
The population has a known seasonal pattern and grows 0.5% each quarter.
At each origin, use the observed deviations and the known persistence
to price four future markets at conditional mean inputs. No future shock
enters a plan. This plug-in scenario omits nonlinear uncertainty and has
more economic information than the four statement-only baselines.

[Projection](../src/quant_engine/corporate/projection.py) rounds sales,
variable cost and cash taxes to whole dollars. Operating working capital
absorbs 12% of sales and capex uses 3%. The issuer pays 25% on positive
profit with no loss credits. Quarterly overhead, depreciation and dividends
are 450, 120 and 100. CFO equals net income plus depreciation less the
increase in working capital. Equipment, cash, retained earnings and equity
roll forward separately. Each quarter must pass all [accounting identities](issuer_accounts.md).
The simplified calendar-year firm permits only fixed, interest-free debt.
`project` returns `ProForma` accounts whose dates identify scenario
quarters. Filing snapshots and forecast replay reject these objects and
their generated filing IDs, such as `projection-2025Q2`. In the simulation,
only the market outcome after the realized shock receives an `Account`
with its own filing ID and a 35-day publication lag.

For interest-bearing debt, inventory and refinancing, use the separate
[quarterly operating model](integration.md#operating-forecasts). It also
supports forecast revisions within a quarter. Its operating assumptions
and scoring calendar differ from those of the original comparison.

Pass a mapping from (symbol, origin ordinal) to a dated four-quarter
`Plan` to require this fifth forecast. A missing or late plan excludes the
target from the common comparison. Additional macro paths supplied by an
analyst are assumptions. The [tests](../tests/test_issuer_forecast.py)
replay prefixes, delay filings, change labels, refit by hand and check
cash and equipment constraints.

## Reference runs

| Synthetic horizon | Common targets | Seasonal MAE | Ratio | OLS | Tree | Linked | Linked coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37 | 248.24 | 227.02 | 219.55 | 266.79 | 140.68 | 31/37 |
| 4 | 31 | 253.13 | 361.66 | 289.81 | 260.07 | 176.77 | 27/31 |

The archived study uses the public filing-day clock, FY2020–24 and the
cutoff above. It has no dated product quantities or cost plans. On common
first releases the direct models scored 9/3 quarters for AAPL, 7/1 for
AMZN and 9/3 for MSFT at horizons 1/4. XOM and JPM remained in the
exclusion counts. Missing inputs and warm-up left neither with a matched
target. Four-quarter OLS and tree forecasts had no mature interval sample.
The fixed issuer list, reconstructed clock and short series limit this to
a pipeline check. A stable ranking of methods would require more data.
