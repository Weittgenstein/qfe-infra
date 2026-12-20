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


def test_model_index_connects_families_to_evidence():
    docs = ROOT / "docs"
    index = (docs / "models.md").read_text(encoding="utf-8")
    pages = sorted((docs / "models").glob("*.md"))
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
            for group in ("src/qfe_infra", "examples", "tests", "docs"):
                assert any(p.is_relative_to(ROOT / group) for p in paths), (title, group)
            assert re.search(r"^\*\*(Synthetic|Historical|Controlled)", section, re.M), title
