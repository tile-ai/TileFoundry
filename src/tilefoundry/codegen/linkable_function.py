"""A function's source declaration and definition before linking."""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core

from .signature import CallableSignature


@dataclass(frozen=True)
class LinkableFunction:
    """One function's pre-link source, in both of its positions.

    ``name`` is what the program calls the function. ``declaration`` is what a caller has to
    see and ``definition`` is the implementation. ``signature`` states how C++ calls it, and
    ``exported`` whether the library registers it. A target adds what its module needs.
    """

    name: str
    declaration: str
    definition: str
    function: core.PrimFunction | None = None
    signature: CallableSignature | None = None
    exported: bool = False

    @classmethod
    def create(
        cls, target, ctx: valuation.Context, name: str, symbol: str, written: dict[int, LinkableFunction]
    ) -> LinkableFunction:
        """Write ``ctx.function``; *symbol* is the root of every C++ name it takes."""
        raise tilefoundry_target.UnsupportedCapabilityError(
            f"{tilefoundry_target.summary(target)}: no code generator"
        )


__all__ = ["LinkableFunction"]
