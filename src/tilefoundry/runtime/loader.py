"""Bind a linked library's entry into the ``CompiledModule`` its target uses."""

from __future__ import annotations

from .module import CompiledModule


def load_linked_module(linked: "LinkedModule", target) -> CompiledModule:
    """Load *linked*'s shared library and bind its entry, for a Module of *target*."""
    return target.resolve(CompiledModule, linked)


__all__ = ["load_linked_module"]
