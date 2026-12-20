# Models for an integrated study

[Model index](../models.md) · [Study design](../../examples/monetary_policy_to_execution/README.md) · [Results](../research_evidence.md#monetary-policy-and-market-execution)

### Which part of a structural model can I reuse?

Consult the [catalog](../../src/quant_engine/economics/reference.py) for
Aiyagari, two-asset HANK and RBC specifications. The [driver](../../examples/reference_models.py)
solves a calibration or uses a local archive to build a dated snapshot.
The [checks](../../tests/test_reference_models.py) exercise restoration,
equilibrium conditions and the frozen training sample.

**Historical calibration.** [SCF income profiles and GDP first releases](../reference_models.md)
inform different models. A household response to a policy shock still
depends on specified preferences, constraints and market clearing.

### How does a change in demand reach a valuation?

The [transmission study](../../examples/transmission.py) combines
[heterogeneous choice and dynamic operations](../../src/quant_engine/economics/transmission.py)
with conditional claim prices. Separate [operating forecasts](../../src/quant_engine/corporate/operations.py)
record quarterly deliveries, production, debt service and working capital.
[Tests](../../tests/test_transmission.py) compare a homogeneous demand
limit and a small dynamic game. [Cash flow checks](../../tests/test_integrated_operations.py)
reconcile receipts and payments with income and balance sheet changes.

**Synthetic.** Follow the [valuation assumptions](../transmission.md)
before transferring a result between firms. The example's credit, pricing
and maintenance rules require empirical support in another market.

### What is priced in and what can be predicted?

The [expectations module](../../src/quant_engine/corporate/expectations.py)
solves conditional margins and estimates joint return scenarios. The
[analyst](../../examples/monetary_policy_to_execution/research.py) supplies
features and selects an allocation. [Tests](../../tests/test_integrated_expectations.py)
reprice conditional solutions and check forecast scores independently.

**Controlled comparison.** [The return model](../integration.md#market-expectations-and-physical-forecasts)
links signals to realized holding periods. A share price alone cannot
identify growth, profitability and a discount rate.

### What survives funding and execution?

The [investment study](../../examples/investment_system.py) compares
[finite control policies](../../src/quant_engine/investment/control.py),
[index puts](../../src/quant_engine/investment/protection.py) and
[execution schedules](../../src/quant_engine/investment/execution.py).
Check the [Bellman benchmark](../../tests/test_investment_control.py)
and [actual liquidity and fees](../../tests/test_investment_execution.py)
separately.

**Synthetic.** [Seven policies](../integrated_investment.md) face 64 paths
with known transition probabilities. The flagship estimates quarterly
returns and uses a separate portfolio rule.

### Can a second analyst reproduce a decision?

The [mission driver](../../examples/integrated_mission.py) gives the
[analyst](../../src/quant_engine/integrated_mission.py) a dated brief and
bounded choices. [Review tests](../../tests/test_integrated_mission.py)
check the evidence, action, grants, recovery and independent account.

**Controlled comparison.** [Script and local model evaluations](../integrated_agents.md)
cover six cases per arm. A directed prompt stands in for assistance.
The study includes no measured human performance.
