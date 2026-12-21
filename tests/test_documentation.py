"""Run the public tutorials verbatim in an installed Python environment."""
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run_tutorial(document, cwd):
    source = (ROOT / document).read_text(encoding="utf-8")
    code, = re.findall(r"^```python\n(.*?)^```$", source, flags=re.MULTILINE | re.DOTALL)
    return subprocess.check_output([sys.executable, "-I", "-c", code], cwd=cwd, text=True)


def test_readme_python_api():
    lines = run_tutorial("README.md", ROOT).splitlines()
    assert "DEMO" in "\n".join(lines)
    assert float(lines[-1]) == 100798.70


def test_standalone_strategy_tutorial(tmp_path):
    assert run_tutorial("docs/extensions.md", tmp_path).strip() == "Final equity USD 10,027.40"
    assert not list(tmp_path.iterdir())


def linked_sections(index_file, directory, required_groups):
    docs = ROOT / "docs"
    index = (docs / index_file).read_text(encoding="utf-8")
    pages = sorted((docs / directory).glob("*.md"))
    assert pages
    for page in pages:
        assert f"]({page.relative_to(docs)}" in index
        sections = page.read_text(encoding="utf-8").split("\n### ")[1:]
        assert sections, page
        for section in sections:
            title = section.splitlines()[0]
            links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", section)
            paths = [(page.parent / link).resolve() for link in links if "://" not in link]
            for path in paths:
                assert path.exists(), (title, path)
            for group in required_groups:
                assert any(p.is_relative_to(ROOT / group) for p in paths), (title, group)
            yield title, section


def test_model_index_connects_families_to_evidence():
    groups = ("src/qfe_infra", "examples", "tests", "docs")
    for title, section in linked_sections("models.md", "models", groups):
        assert re.search(r"^\*\*(Synthetic|Historical|Controlled)", section, re.M), title


def test_audit_entries_link_to_implementations_and_checks():
    for title, section in linked_sections("model_audit.md", "audit", ("src/qfe_infra", "tests")):
        action = re.findall(r"^\*\*(.+?)\*\*", section, re.M)
        assert len(action) == 1, title
        assert action[0] in {"Retain", "Validate", "Extend", "Reference only", "Integrate", "Defer"}, title
