"""Reverse-mode rules keyed by the Op class or Module they differentiate."""

from __future__ import annotations

from collections.abc import Callable

from tilefoundry import dispatch
from tilefoundry.ir import core

__all__ = ["module_rule", "register", "registry"]


class ModuleRegistry:
    """Module reverse-mode rules keyed by object identity and latest ``Module.name``."""

    def __init__(self) -> None:
        self.instances: dict[int, tuple[core.Module, Callable]] = {}
        self.names: dict[str, Callable] = {}

    def register(self, target: core.Module, rule: Callable) -> None:
        if id(target) in self.instances:
            raise RuntimeError(f"autodiff_rule: {target.name} already registered")
        self.instances[id(target)] = (target, rule)
        self.names[target.name] = rule

    def get(self, module: core.Module) -> Callable | None:
        held = self.instances.get(id(module))
        if held is not None:
            return held[1]
        return self.names.get(module.name)


registry = dispatch.Registry("autodiff_rule")
modules = ModuleRegistry()


def register(target: object) -> Callable[[Callable], Callable]:
    """Register a reverse-mode rule for an Op class or a ``core.Module``."""
    if not isinstance(target, core.Module):
        return registry.register_for(target)

    def decorate(rule: Callable) -> Callable:
        modules.register(target, rule)
        return rule

    return decorate


def module_rule(module: core.Module) -> Callable | None:
    """The registered reverse-mode rule for *module*, by identity then by name."""
    return modules.get(module)
