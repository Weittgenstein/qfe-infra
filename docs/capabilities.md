# Finding a method in an installed package

Can an IV study cluster by firm and quarter? Does a household model price
equity? Begin with the public entries available in this installation. The
[method index](../src/qfe_infra/capabilities.py) works offline with base
dependencies. These commands require the cycle-six code.
The short form `qfe capabilities` uses the same parser and JSON responses.

```sh
python -m qfe_infra.capabilities
python -m qfe_infra.capabilities search "two-way clustered IV"
python -m qfe_infra.capabilities inspect panel_iv
python -m qfe_infra.capabilities evidence panel_iv
qfe capabilities search "interest rate shock"
```

The overview lists a curated subset of the package. Search counts distinct
keywords and returns up to five matches, breaking ties by id. Use a narrower
term if the response reports additional results. Search order has no
statistical meaning. An empty search leaves support unknown. Check the
[broader model index](models.md) and the installed version before declaring
a method unavailable.

Inspection shows assumptions, limits, the public import and missing runtime
names. Evidence supplies an executable synthetic example, a proposed check
and a test path relative to the corresponding source tree. Wheels contain
the example text. Obtain the tests from the matching checkout. Read an
example before executing it in a separate environment. Discovery runs none
of the examples.

## A choice with economic consequences

```python
from qfe_infra.capabilities import discover, constraints

for candidate in discover("search", "HANK")["matches"]:
    key = candidate["id"]
    card = discover("inspect", key)
    print(key, card["period"], card["outputs"], card["limitations"])
    print(constraints(key, period="quarter", inputs_ready=False, authorized=False))
```

The [two-cohort benchmark](reference_models.md) has endogenous portfolio
choice and uses abstract model periods. The [quarterly model](heterogeneous_policy.md)
has a changing distribution with restricted retirement assets. An equity
wealth effect requires additional modeling in the latter. A researcher who
needs both mechanisms may decline both candidates.

The period check is literal. The caller declares data readiness and the
existence of a grant. The runtime probe checks top-level imports or the Julia
executable on PATH. It cannot check versions, the [CE1 depot](economics.md#ce1),
data rights, numerical convergence or authorization. No result confers authority.
Use the [host-bound catalog](model_missions.md) for an L1 calibration, a pinned
L2 reference or a private L3 study. These levels describe ownership and
evidence rather than empirical maturity.

## Read the contract before reusing a number

* For `panel_iv`, pass one or two aligned cluster columns. Include explicit
  effects in controls, dropping a category from each set because the estimator
  adds an intercept. The debiased covariance and few-cluster limitations matter.
  Direct use of linearmodels shares a numerical backend.
* For `european_option`, compare the example with `forward`. Only the latter
  takes proportional carry directly. Under constant yield, a prepaid spot
  transformation for a European price requires a chain-rule adjustment for
  spot delta. An independent bump should perturb the original spot.
* For `ewma`, check initialization, the lag of the conditional series and the
  actual forecast horizon. Compare integrated variance with a geometric sum.
  Repeating the same pandas update would give weak independent evidence.

## Read-only clients

With the MCP extra, a host can offer this separate stdio profile.

```sh
python -I -m qfe_infra.lab.integrated --capabilities --max-calls 8 --seconds 90
```

The `qfe_research` server advertises `capabilities.v1` with one read-only
tool, `research_discover`. Use `{}` or, for example,
`{"view":"search","term":"EWMA"}`. The tool accepts no study packet,
file, permission override or other operation. Each receipt commits to the
returned result. Denials consume calls. Existing issuer and `models.v1`
sessions remain separate. The packaged lab skill describes both routes.
A benchmark workspace does not automatically enable a discovery session.

The [QAH model mission](../src/qfe_infra/model_mission.py) gives its first
choice the same public method titles. Its two allowed actions, evidence
binding, fit and grant remain host-controlled. A mission never gains the
right to invoke arbitrary discovered functions.

[Method tests](../tests/test_capabilities.py) bound the overview to 1 KiB
and each exact-id search, inspection and evidence sequence to 4 KiB in
aggregate under Python's default JSON encoding. [Client tests](../tests/test_capability_clients.py)
compare actual CLI and MCP results and check the QAH menu. These are payload
measurements. They do not measure model tokens or human comprehension.
