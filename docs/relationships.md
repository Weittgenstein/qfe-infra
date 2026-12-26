# Economic relationships and substitutions

A [method entry](capabilities.md) exposes its incoming and outgoing
[relationships](../src/qfe_infra/relationships.py) along with its inputs.
Follow an edge in either direction to find a related question. Only the
stated direction describes a possible flow of information. Edges are local,
conditional and generally non-transitive. A missing edge means unreviewed.
The project owns the economic argument for any substitution.

| Question | Mechanism and mapping | Falsification or limit |
|---|---|---|
| Does policy change spending? | Compare [locked balances](heterogeneous_policy.md) with [portfolio repricing](economics.md#ce5). A survey can inform initial stocks. | Equating the clocks or treating a cross-section as transitions invalidates the comparison. |
| Does a firm gain from household demand? | Specify exposure, cancellation, capacity and payment rules in a [separate study](flagship_attribution.md). | A changed order can leave current deliveries unchanged. |
| How much cash can be distributed? | Subtract net investment from NOPAT. Match nominal quarterly enterprise flows to the discount period. | Substituting earnings ignores reinvestment. Enterprise value includes senior claims. |
| Does a price imply a trade? | Build a physical forecast over a stated holding period, then specify a mandate and a sizing rule. | Neither a Q price nor a valuation gap identifies the expected return. |
| What did the account receive? | Use a dated [execution audit](decision_audit.md) and reconcile receipts. | A proposal or an aggregate trade print supplies no individual fill. |

Run `python examples/economic_links.py` with the base installation. The
[study](../examples/economic_links.py) records measurement time, information
availability and units on each side of three public transformations.

1. Under equal compounding, the quarterly yield is
   `expm1(log1p(annual)/4)`. This converts effective rates, never policy shocks.
2. Nominal quarterly cash to the firm equals NOPAT plus depreciation less
   capital expenditure and the increase in operating working capital.
   Assuming four equal future payments and zero residual value belongs to
   the example. The last measured flow does not determine these payments.
3. For observed spot S and physical expected exit price P and cash D per
   share over the same horizon, expected total return is (P + D − S)/S.
   Assume all payments at exit, no costs and no interim reinvestment.
   The expected values are additional inputs. Build a distribution separately
   for a decision that depends on risk.

`derive` binds a result to its ordered inputs and computation time. These
bridges check a common issuer and reference date at a supplied cutoff.
The caller must select the correct vintage, justify assumptions and
apply a staleness policy. See the [alternative calculation and rejection
tests](../tests/test_relationships.py). An explicit mapping can extend
these conventions without introducing a shared base class for solvers.
