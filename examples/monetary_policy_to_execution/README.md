# From Monetary Policy to Market Execution

Which firms lose orders when borrowing becomes expensive? Can an investor
improve a decision using that information? Three fictional homebuilders
compete for buyers. You can trace a rate announcement to the resulting
forecast revisions, implementation costs and settled positions.

## Run a stock portfolio

Use a fresh directory and install the development checkout. This example
uses APIs added after 0.2.0. The default study needs NumPy and pandas.
The following commands start at the source root with an active environment.

```bash
python -m pip install .
work=$(mktemp -d)
cp -R examples/monetary_policy_to_execution "$work/study"
cd "$work"
python -m study.generate public
mv study/generate.py generator.disabled
python -m study.run public/public.jsonl stocks
python -m study.run public/tape.csv replay
cmp stocks/study.json replay/study.json
python -I -S study/verify.py stocks/study.json
```

Use new output directories for each run. The public records and the reversed
CSV tape describe the same releases. The JSON records include their units.
The CSV adapter uses the [separate dictionary](schema.py). Neither research
program imports the generator. The host holds the archive and supplies a
new immutable prefix to the analyst at each event. Future data are needed
by the host to execute and score later. These process and API boundaries
assume cooperative code. Run untrusted research in separate restricted
environments with only the current prefix mounted.

## Operations and risk

```bash
python -m study.run public/tape.csv hedged --dynamic --protection optimal --rule optimal
python -I -S study/verify.py hedged/study.json
python -m study.experiments public/public.jsonl > comparison.json
```

The third command compares eleven policies and research specifications on
one common history. It includes a two-by-two experiment on demand and
interest expense and a separate [subscription business](subscriptions.py).
Install the econometrics extra and add `--intervals` for paired error intervals.
To fit a decision tree as well as pooled ridge models, install the ML extra
and add `--tree` to a study. Optional extras must come from the same checkout.

- **Calendar.** A quarter ends at midnight UTC. The report is published
  15 weekdays later at 18:00 and reaches the user 23 minutes later. Issue
  a forecast at 19:00. On weekday 25 a policy announcement arrives at 19:23
  and a sometimes missing survey at 20:00. Revise the forecast at the
  21:00 close. A survey correction released at the close is unavailable
  until 21:23. Decisions trade at or after 14:30 the next weekday. The
  final close settles any expiring hedge and marks the account. The
  artificial calendar excludes weekends and has no exchange holidays.
- **Households.** Assume USD 95,000 mean annual buyer income with the
  reference HANK young income profile. A 30-year loan at 80% loan to
  value has a monthly rate of one twelfth the quoted annual rate. Debt
  service may absorb at most 30% of income. The empirical mortgage spread
  is unknown. The generator draws a noisy spread. Policy surprises and
  mortgage rates are separate observations.
- **Structural option.** Supply `--model /path/to/model.json` to load a
  verified two-asset HANK solution available before the first forecast.
  Map one quarter of the annual surprise to a log model-period innovation
  and use the declared persistence. Apply relative consumption movements
  to buyers' budgets. Both mappings are assumptions. A dated 2022 survey
  calibration cannot enter the default history starting in 2014.
- **Products.** [The analyst](builders.py) combines filings and leads with
  heterogeneous logit shares in a market of 100 potential buyers. Opening
  orders net of cancellations and 35% of new orders are eligible for
  delivery, capped at 18. The basic policy targets five units of finished
  inventory. The dynamic alternative solves two conditional periods and
  implements only the first production choice. Unfilled current sales
  opportunities expire inside that optimization. Contracts still outstanding
  remain in the issuer's separate order ledger.
- **Accounts.** Record sales on delivery, pool inventory costs and refinance
  the next maturity. Interest on opening debt uses a quarterly rate of
  (annual policy rate + 0.02) / 4. Operating costs exclude interest. Tax is
  25% of positive pretax income. Each forecast is scored against the first
  disclosed operating cash flow in whole USD. Figures describe nonfinancial
  firms with calendar quarters and constant shares.
- **Valuation.** Annualize first-quarter FCFE by adding three quarters of
  net income at maintenance investment. Project five annual payments growing
  2%, with an assumed final liquidation payment equal to opening book equity.
  Discount at the policy rate plus seven percentage points. Attribute the
  change symmetrically to payments and rates. A separate enterprise DCF
  asks which operating margins justify the quote under alternative growth,
  reinvestment and duration assumptions. If no margin in the grid is feasible
  for one firm, abstain for the complete cross-section.
- **Prediction.** Price innovations have a common factor, firm noise and
  exposure to policy and demand shocks. They never target the analyst's DCF.
  Fit quarterly simple returns from the next open to the next decision close
  only after eight complete return panels. Use 16 date draws per specification.
  The methods add financial, implied valuation and macro signals to last
  quarter's price change. Equal-weight the resulting distributions. A market
  regression and resampled basis residual provide index scenarios.
- **Investment.** Choose the best CRRA allocation with risk aversion three
  on a ten-percentage-point grid with 80% invested and 40% per stock at most.
  Round down to whole shares and budget three cents per share traded.
  Compare full exposure, half exposure and protection on the same scenarios
  with a 35% expected shortfall cap on the worst 10%. A full lot of puts
  covers ten index units. Use the nearest listed strike and a quarterly
  cash settlement. Q premiums use the annual policy quote as a flat continuous
  rate and the observed annual volatility input. At decision time apply
  returns to close marks, assuming no expected overnight gap. Actual
  execution uses a separately observed next open, two venues, spread, impact
  and one cent per filled share or contract. Residual cash earns zero.
- **Audit.** [The standard-library verifier](verify.py) checks financial
  roll-forwards and CFO errors against exported first disclosures. It
  recomputes means, population covariances and forecast scores from the
  equally weighted draws, using pairwise distances for CRPS. Return moments
  and scores must agree within 1e−12. The verifier reconstructs stock
  choices, each hedge budget, expiry wealth and tail constraints before
  rebuilding custody from actual fills and fixings. Reported costs and
  wealth are in cents. The host retains the original archive. Authenticity,
  economic identification and predictive validity need independent evidence.

## An independent analyst

Install the tools extra from the same revision. Research alone is the default
when `--agents` is set. Supply `--paper` and `--score-agent` separately to
authorize a simulated sleeve and an outcome comparison. With the qah extra,
`--gguf /path/to/model.gguf` replaces the script in the three agent arms.

```bash
python -m study.run public/tape.csv review --dynamic --protection optimal --rule optimal \
    --agents --paper --score-agent
python -I -S study/verify.py review/study.json
```

Use the first issuer on the last scheduled decision date. If the forecast
is missing, report that the exercise is unavailable. The independent
analyst challenges the normalized FCFE with a growing perpetuity. The
separate paper account begins with USD 100,000 and roughly 10% in the
issuer. This review cannot modify the original portfolio. A fixed direction
stands in for human assistance. A script supplies the default control.

## Transfer to a private project

Start from the data dictionary. Map issuer identifiers, units, release dates,
revisions, corporate actions and exact trading sessions before replacing the
provider. Re-estimate the income mapping, choice probabilities, credit terms,
recognition rules and risk model. Supply your own industry function to
`study` and verify its balance sheet and dated outcomes independently.
The subscription fixture uses renewals and quarterly billing in place of
construction. It exercises the same forecasting, risk and execution code.
It demonstrates portability between two simple businesses. Real market
capacity, information access and predictive performance require separate
historical and prospective tests.
