"""Exercise the actual advanced reading paths, including each counterexample."""
from pathlib import Path
import re

import pytest


DOCUMENT = Path(__file__).parents[1] / "docs" / "teaching.md"
TEXT = DOCUMENT.read_text(encoding="utf-8")
PATHS = re.split(r"^## T\d\d · ", TEXT, flags=re.M)[1:]


def test_path_inventory_and_source_links():
    assert re.findall(r"^## (T\d\d) · ", TEXT, re.M) == [f"T{i:02}" for i in range(1, 11)]
    for path in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", TEXT):
        assert (DOCUMENT.parent / path).is_file(), path
    for section in PATHS:
        assert "**Exercise.**" in section and "](../" in section
        assert re.search(r"\*\*(Exemplary|Critical|Research)\.\*\*", section)


@pytest.mark.parametrize("number", range(1, 11), ids=lambda n: f"T{n:02}")
def test_teaching_path(number):
    if number == 4:
        for dependency in ("arch", "linearmodels", "statsmodels"):
            pytest.importorskip(dependency)
    if number in (3, 5, 6, 8, 10):
        pytest.importorskip("scipy")
    if number == 9:
        pytest.importorskip("pydantic")
    source, = re.findall(r"^```python\n(.*?)^```$", PATHS[number-1], re.M | re.S)
    calculation, fault = source.split("# Counterexample")
    assert "assert " in calculation and "assert " in fault
    # Preserve document line numbers in failures. Each block has its own study state.
    first = TEXT[:TEXT.index(source)].count("\n")
    code = compile("\n"*first + source, str(DOCUMENT), "exec", optimize=0)
    exec(code, {"__name__": "__main__"})
