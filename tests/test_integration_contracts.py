from dataclasses import replace
from datetime import timedelta
import pytest

from qfe_infra.integration import Quantity, Observation, Information, observe, derive, ExecutionClock
from qfe_infra.corporate.accounting import benchmark
from qfe_infra.corporate.projection import Drivers, project
from qfe_infra.fundamentals.statements import validated
from qfe_infra.fundamentals.store import StatementStore

A = "2024-01-01T00:00Z"
B = "2024-02-01T20:00Z"
C = "2024-02-01T21:00Z"
D = "2024-02-01T21:01Z"
USD = Quantity("USD", "quarter", "flow", "issuer", "nominal USD")
BASE = Observation("X", "cfo", USD, 5, A, A, A, "file")


@pytest.mark.parametrize(
    "field,value",
    [
        ("frequency", "year"),
        ("measure", "Q"),
        ("kind", "stock"),
        ("unit", "EUR"),
        ("basis", "real USD 2000"),
        ("population", "per share"),
    ],
)
def test_unit_mismatch(field, value):
    with pytest.raises(ValueError, match="Incompatible"):
        BASE.read(replace(USD, **{field: value}))


def test_delayed_parameter_and_filing():
    parameter = replace(
        BASE,
        name="beta",
        value=2,
        spec=Quantity("ratio", "quarter", "parameter", "issuer", "unitless"),
        role="estimated",
        method="OLS on first releases",
    )
    rows = [BASE, parameter]
    future = [replace(x, value=4, published_at=B, available_at=D, source="revision") for x in rows]

    def forecast(info):
        y, b = [info.history("X", name)[-1] for name in ("cfo", "beta")]
        return derive(
            [y, b],
            entity="X",
            name="model",
            spec=replace(USD, measure="P"),
            value=y.read(USD) * b.read(parameter.spec),
            completed_at=info.as_of,
            method="linear",
        )

    earlier = observe(rows, as_of=C)
    assert earlier == observe(reversed(rows + future), as_of=C)
    assert forecast(earlier).value == 10
    later = observe(rows + future, as_of=D)
    assert forecast(later).value == 16 and forecast(later).source != forecast(earlier).source
    assert later.history("X", "cfo", first=True) == (BASE,)
    assert later.digest != earlier.digest
    with pytest.raises(ValueError):
        Information(C, future)
    with pytest.raises(ValueError):
        observe(rows + rows, as_of=C)
    with pytest.raises(ValueError):
        derive(future, entity="X", name="y", spec=USD, value=3, completed_at=B, method="OLS")


def test_late_old_release_and_withdrawal():
    amendment = replace(BASE, value=None, published_at=B)
    late = replace(BASE, available_at=D)
    series = observe([amendment, late], as_of=D)
    assert series.history("X", "cfo") == (amendment,)
    assert series.history("X", "cfo", first=True) == (amendment,)
    with pytest.raises(ValueError):
        amendment.read(USD)
    with pytest.raises(ValueError):
        replace(BASE, role="truth")
    with pytest.raises(ValueError):
        replace(BASE, available_at="2010-01-01")
    with pytest.raises(ValueError):
        replace(BASE, value=float("nan"))
    with pytest.raises(ValueError):
        replace(BASE, role="filtered")


def test_clocks():
    ok = ExecutionClock(A, B, C, D, D)
    assert ok.received_at - ok.executed_at == timedelta(minutes=1)
    for key in ["settled_at", "received_at", "executed_at"]:
        with pytest.raises(ValueError):
            replace(ok, **{key: A})


def test_disallow_projections_before_database_or_panel_materialization():
    (row,) = project(benchmark()[0], [Drivers(1, 1, 1, 0, 0, 0, 0, 0, 0.2)])
    for item in [row, replace(row, filing_id="looks-real")]:
        with pytest.raises(ValueError, match="Pro forma"):
            validated([item])
        with pytest.raises(ValueError, match="Pro forma"):
            StatementStore(None).ingest([item], vendor="X", exchange="X")


def test_independent_archive_formats(tmp_path):
    from examples.monetary_policy_to_execution.providers import tape, records, write_records

    write_records(tmp_path / "a", [BASE])
    (tmp_path / "b").write_text(
        "ticker,series,number,period,release,receipt,accession,role,method\n"
        f"X,cfo,5,{A},{A},{A},file,observable,\nX,cfo,7,{A},{B},{D},update,observable,\n"
    )
    left = observe(records(tmp_path / "a"), as_of=C)
    right = observe(tape(tmp_path / "b", {"cfo": USD}), as_of=C)
    assert left.digest == right.digest
    later = observe(tape(tmp_path / "b", {"cfo": USD}), as_of=D)
    assert later.history("X", "cfo")[-1].read(USD) == 7


def test_export_after_computing_digest(tmp_path):
    from examples.monetary_policy_to_execution.providers import records, write_records

    info = observe([BASE], as_of=B)
    digest = info.digest
    write_records(tmp_path / "records", info.versions)
    assert observe(records(tmp_path / "records"), as_of=B).digest == digest
