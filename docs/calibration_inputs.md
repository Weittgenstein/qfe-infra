# Phase 45 · Dated calibration inputs

[Survey implementation](../src/qfe_infra/economics/us_survey.py) · [Terminal payoffs](../src/qfe_infra/research/labels.py) · [Tests](../tests/test_calibration_inputs.py)

## Survey uncertainty

Run `.venv/bin/python examples/us_survey.py` with the [local SCF files](public_surveys.md).
The optional `--fetch-missing` flag acquires missing files from the
[Federal Reserve](https://www.federalreserve.gov/econres/scf_2022.htm).
The summary and the Stata replicate archive have distinct publication
and local receipt times. `--as-of` rejects either input before receipt.
A changed upstream edition needs a separate review of survey definitions,
units, keys and weights.

For each statistic, average the five implicate estimates, including
separate weighted quantiles. On the first implicate, match the 999 pairs
of WT1B and MM columns by numeric suffix. Multiply each weight by its
multiplicity. Only a jointly missing pair indicates exclusion.
[Survey guidance](https://www.federalreserve.gov/econres/files/Standard_Error_Documentation.pdf)
and the [SCF calculation guide](https://cran.r-project.org/web/packages/scf/vignettes/SCF-guide.html)
motivate the variance calculation. Add the sample covariance across
replicates to 1.2 times the sample covariance across imputations.
Return both matrices and the coordinate order. Quantiles use the first
observation at or above the requested cumulative weight.

The 2022 extract has 4,595 households. At the local cutoff
2026-12-21 05:26 UTC the pinned files gave the following estimates.
Monetary values use the November 2026 extract's 2025 dollars.

| Statistic | Estimate | Standard error |
| --- | ---: | ---: |
| Mean normal income | 143,747.84 | 2,876.42 |
| Mean assets | 1,298,284.12 | 26,139.25 |
| Mean debt | 138,836.72 | 3,128.38 |
| Mean net worth | 1,159,447.40 | 25,017.31 |
| Median net worth | 210,212.59 | 8,532.66 |
| Median liquid balance | 8,564.61 | 475.09 |
| Log normal income standard deviation, ages 25–54 with positive income | 0.88152 | 0.01633 |

A separate loop joined the first implicate by Y1 and recomputed 999 mean
net worth estimates with scalar sums and Python's sample variance.
Both the mean and combined standard error agreed within USD 1e−7.
Imputation uncertainty is substantial for some statistics. Keep covariance
when calibrating ratios and avoid inverting a singular set of balance
sheet identities. Cross-sectional dispersion alone cannot distinguish
persistent earnings risk, transitory shocks or age effects.

## Selection at exit

`terminal_returns(panel, events, horizons, as_of=...)` returns the
labels and a same-shaped reason table. Each event gives a symbol,
effective session, first known session and a cash amount per share held
immediately before the effective open. Include any same-day distribution
in this single settlement amount. The panel should independently mark
the end of trading. Supply the latest visible settlement for each exit.
Earlier dividends and splits affect the claim, which is held as zero-rate
cash through the planned horizon. Zero is a known total loss on the
remaining shares. A missing payment or a gap in prior action history
leaves the return unknown. Entry on or after a terminal event is impossible.

In the test a USD 100 purchase receives USD 2, then splits into two
shares worth USD 60 each in cash. The mature gross return is 22%.
Before the amount is known the missing exit stays unscored. Compare
counts by reason and cohort before dropping labels. Rebuild a training
prefix at every origin. These conventions cover cash termination only,
with no merger shares, recovery delay discount or imputed liquidation.
