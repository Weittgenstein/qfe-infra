# Model index

[Research evidence](research_evidence.md) · [Commands by question](workflows.md) · [Setup](getting_started.md) · [Validation record](validation.md)

Start with a quantity you want to explain, price or choose. Each entry links
the assumptions and parameter choices to the implementation, a worked example,
a check and the limits of the evidence. For the same economy viewed through
three different objectives, start with [pricing and investor welfare](research_evidence.md#pricing-and-investor-welfare).
For limits on reuse and proposed independent checks for each question, see
the [model and methodology audit](model_audit.md).

For the fifth cycle, see [estimation, model risk and transfer](models/transfer.md).
It links each question to code, a worked example, tests and evidence.
The [replication study](replication.md) explains which results can be
reproduced in a separate project.

## Compare methods in the development build

The [searchable index](capabilities.md) covers selected public methods in
the [cycle-six checkout](getting_started.md#install-from-a-checkout). The
released 0.3.0 package already has both household models below. The new
index and the experiments that target a rate or transfer a calibration
require the development build.

Try `python -m qfe_infra.capabilities search HANK`. Choose a model by the
mechanism the question requires. The [relationships](relationships.md)
specify assumptions and counterexamples for individual links.

| Question | Entry and mechanism | What to check |
| --- | --- | --- |
| How does equity repricing affect a household portfolio? | [`hank`](economics.md#ce5) solves a two-cohort economy with bonds and stocks in Julia. | Python checks equilibrium conditions. Supply a separate argument for the length of a model period. |
| How does spending differ by liquidity? | [`distributional_hank`](heterogeneous_policy.md) tracks liquid savings, locked pensions and quarterly changes in the household distribution in Python. | Verify market clearing and distinguish initial cohorts from changing wealth ranks. This model has no active equity choice. |
| Which innovation delivers the quoted yield change? | [`rate_target`](policy_experiment.md) inverts the quarterly model on a specified branch. | Recompute the nonlinear response in the requested units. A local solution leaves global uniqueness open. |
| How much of the response changes with a pension rule? | [`attribution`](calibration_transfer.md) compares orders of substitution. The study solves each receiving economy again. | Hold the intervention fixed and reconcile contributions to the joint difference. Their allocation can depend on order. |

If a question requires both portfolio choice and a changing wealth
distribution, explain the missing mechanism before proposing an extension.
The [design review](research_design.md) allows a simpler study or a reason
to stop. For other methods and families, use the full topic guides below.

## Find a model

For an example of several models in one user project, follow
[policy news through allocation and execution](research_evidence.md#policy-news-and-trading-costs).
The pricing kernel and the investor's decision rule are separate assumptions.

| Research question | Model families |
| --- | --- |
| Can a change in household borrowing costs affect an executed portfolio? | [Reference models, issuer forecasts, hedges and execution](models/integration.md) |
| What could be observed or identified? | [Macro releases, policy surprises, firm margins and demand](models/economics.md#dated-observations) · [Signals, panel econometrics and identification](models/empirical.md#signals-and-inference) |
| How do competition and financing affect issuer value? | [Financial statements, operating forecasts, valuation, structural models and issuer research](models/issuers.md) |
| How do private choices transmit shocks? | [Households, corporate investment, DSGE and HANK](models/economics.md#households-firms-and-policy) · [Structural estimation and forecast validation](models/economics.md#estimation-and-validation) |
| Which risks command a price? | [Equilibrium pricing, flows and adverse selection](models/economics.md#equilibrium-prices-and-trading) · [Two-pass pricing, spanning and discount factors](models/empirical.md#pricing-excess-returns) |
| What is a contingent payment worth? | [Diffusions, options, term structures and delivery](models/pricing.md#dynamics-and-claims) · [Premia, hedge accounts and structural scenarios](models/pricing.md#joint-studies) |
| What should a price-taking investor do? | [Consumption, hedging, trading costs and liability risk](models/pricing.md#consumption-and-portfolio-choice) · [Allocation, volatility, borrowing and capacity](models/markets.md#portfolio-construction) |
| What can be learned from past observations? | [Walk-forward ML and neural models](models/empirical.md#learning-from-dated-observations) · [Reinforcement learning and competition](models/empirical.md#learning-decisions) · [Factor discovery and multiple testing](models/empirical.md#evaluating-a-search) |
| What actually reaches the ledger? | [Cash, futures, margin and orders](models/markets.md#trading-and-accounting) · [Ticks, queues and interacting traders](models/markets.md#market-microstructure) · [Paper accounts and supervision](models/markets.md#paper-operations) |
| How is an LLM agent evaluated? | [Tools, memory and recovery](models/agents.md#tools-memory-and-recovery) · [Claims, generated factors and review](models/agents.md#claims-and-validation) · [Portfolio decisions and paper mandates](models/agents.md#allocation-and-supervised-paper-accounts) |

## What changes when new data arrive?

| Object | Example | What to keep or recompute |
| --- | --- | --- |
| Model definition | [Momentum](models/empirical.md#market-and-accounting-characteristics) fixes its return window and lag. | Apply it to the next eligible observation. Changing the window creates a new specification. A strategy chooses its own portfolio weights. |
| Reference calibration and solution | [HANK](economics.md#ce5) supplies household parameters, markets and a policy rule for a benchmark economy. | Preserve the reference case. A new policy or preference calibration can require solving the equilibrium again and rechecking market clearing. |
| Dated estimate | [Structural GDP forecasts](empirical_validation.md) use a training posterior and an AR fit. | Under the frozen protocol, filter each new release and retain the training weights and coefficients. A fresh estimate starts a separately dated comparison. |
| Fitted predictor | [Walk-forward ML](ml.md) fits preprocessing and a predictor at each scheduled refit. | Use only labels mature at that cutoff. Retain the earlier pipeline and predictions. Load only trusted archives. |
| Learned or prescribed policy | [Learning experiments](models/empirical.md#learning-decisions) compare learned behavior with a benchmark. | Preserve the training environment, seeds, reward definition, checkpoints and evaluation states. For a trading mandate, record a separate decision rule, limits and authority. |
| Model weights and task state | [LLM evaluations](models/agents.md) vary the inference model and the runtime independently. | Supply weights or service access. Record model identity, permissions, prompt, budget, inputs and journal. Resuming work does not train the model. |

The [ownership boundary](architecture.md#model-definitions-estimates-and-state)
keeps implementations and reference calibrations in QFE Infra. Private data,
dated fits, model weights, strategy choices and accounts belong to the user.
A reported estimate carries the sample, measurement assumptions and uncertainty
of that study. It has no automatic role in another economy or account.

## Reproduce or extend a result

1. Choose a question above. Open the linked study for its input schema and
   [resource requirements](configuration.md). Use an activated checkout for
   the [example commands](workflows.md). Source links point to the shared
   [implementation](publishing.md#project-identity) behind `qfe_infra`.
2. Start with the supplied example or its linked test. From the checkout
   `python -m pytest -q tests/test_premia.py` runs the matched-payoff checks
   in a [test environment](publishing.md#validation). The same pattern works
   with other linked test files. Some components have a test fixture or Python
   API in place of a standalone CLI.
3. For an empirical replication, match archive digests, sample and observation
   clocks before comparing outputs. For a new study, preserve your own input
   versions and cutoffs, assumptions, estimator settings, seeds, code revision,
   dependencies, failures and diagnostics. See the [experiment registry](experiments.md)
   for factor trials and the [evidence guide](research_evidence.md#types-of-evidence)
   for other workflows.
4. Before passing a result downstream, align units, information dates, horizon,
   asset identity and trading assumptions. A new [strategy](extensions.md)
   also needs execution and accounting checks. Research, holdout access and
   simulated orders have separate authorization.
