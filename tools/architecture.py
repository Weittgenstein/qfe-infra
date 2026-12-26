"""Enumerate static dependencies without importing QFE or its optional backends."""
import ast
from importlib.util import resolve_name
from pathlib import Path


def inventory(root):
    """Yield module, imported modules, cross-package private references and external roots."""
    sources = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        sources[module] = path
    for module, source in sources.items():
        package = module if source.stem == "__init__" else module.rpartition(".")[0]
        edges, private, external = set(), set(), set()
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            base = ""
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                name = ".".join(filter(None, [base, alias.name]))
                target = name if name in sources else base
                if target in sources:
                    if target != module:
                        edges.add(target)
                    if alias.name.startswith("_") and target.rpartition(".")[0] != package:
                        private.add(name)
                else:
                    external.add(name.split(".")[0])
        yield module, sorted(edges), sorted(private), sorted(external)


if __name__ == "__main__":
    import csv
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src/qfe_infra"
    table = csv.writer(sys.stdout)
    table.writerow(["module", "imports", "cross_package_private", "external_roots"])
    for name, *columns in inventory(root):
        table.writerow([name, *(" ".join(items) for items in columns)])
