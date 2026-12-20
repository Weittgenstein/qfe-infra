# From dated observations to investment decisions

A researcher must be able to explain why two numbers can enter the same
equation and when the result became available. The [economic contracts](../src/quant_engine/integration.py)
let an adapter declare units, frequency, stock or flow, population, price
basis and measure. For example, an annual mortgage rate in decimals and an
innovation in a model-period log rate require different declarations.
`Observation.read(expected)` rejects a mismatch. A study supplies the economic
mapping and its parameters. `derive` records the method, ordered input digests
and completion time. The method author remains responsible for the conversion.

## What reaches the analyst

The host normalizes each source into observed releases, estimates, filtered
latent states or explicit assumptions. The period end refers to the underlying
information, including for parameter estimates. Use the maximum of publication
and local availability as the earliest usable time. A forecast has a separate
target period. Never expose private simulated states as estimated inputs.

Pass only `observe(provider, as_of=cutoff)` to an analyst. It materializes
immutable versions and keeps no link to the provider. The latest published
eligible value is used per period, including an explicit withdrawal. With
`first=True` the first accessible release is locked, breaking simultaneous
arrivals by earliest publication. The digest covers the cutoff and all
eligible versions. A new observation can affect a later forecast without
rewriting earlier forecasts. A model parameter update follows the same rule.

This is an information boundary for cooperating code. For stronger isolation,
run the research process with access only to the exported public observations
up to its cutoff. Raw data, future outcomes, the simulator and its seed stay
with the host. The [contract tests](../tests/test_integration_contracts.py)
include a delayed filing and a parameter update at the same close. They also
check that projected statements cannot enter the legacy panel or database.
