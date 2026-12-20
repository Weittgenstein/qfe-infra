"""Resolve historical imports lazily, preserving class and pickle identities."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
from importlib.util import find_spec, spec_from_loader
import sys


class _AliasLoader(Loader):
    def __init__(self, original):
        self.original = original

    def exec_module(self, module):
        # Swap the temporary module after initialization. Returning the original
        # from create_module would overwrite its __spec__ with the alias spec.
        sys.modules[module.__name__] = import_module(self.original.name)

    def get_code(self, fullname):
        # runpy uses get_code rather than exec_module for python -m.
        return self.original.loader.get_code(self.original.name)


class _AliasFinder(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith("quant_engine.") or fullname in {
            "quant_engine.__main__", "quant_engine._aliases"
        }:
            return None
        original = find_spec("qfe_infra." + fullname.removeprefix("quant_engine."))
        if original is None:
            return None
        # runpy uses the origin for __file__ and sys.argv[0] in a -m invocation.
        return spec_from_loader(fullname, _AliasLoader(original), origin=original.origin,
                                is_package=original.submodule_search_locations is not None)


# Install once when this private module is first imported, before filesystem
# discovery can load the same implementation a second time under another name.
sys.meta_path.insert(sys.meta_path.index(PathFinder), _AliasFinder())
