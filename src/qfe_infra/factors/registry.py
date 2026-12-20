"""A registry belongs to one research configuration. Never replace a formula silently."""

from .base import Factor


class FactorRegistry:
    def __init__(self, factors=()):
        self._definitions = {}
        for factor in factors:
            self.register(factor)

    def register(self, factor):
        if not isinstance(factor, Factor):
            raise TypeError("Expected a Factor definition")
        if factor.name in self._definitions:
            raise ValueError(f"Duplicate factor: {factor.name}")
        self._definitions[factor.name] = factor

    def get(self, name):
        try:
            return self._definitions[name]
        except KeyError:
            raise KeyError(f"Unknown factor: {name}") from None

    def catalog(self):
        return [factor.metadata() for factor in self._definitions.values()]
