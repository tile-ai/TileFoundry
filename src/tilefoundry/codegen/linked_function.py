"""A linked function's registration identity and host calling convention."""

from dataclasses import dataclass

from .linkable_function import LinkableFunction
from .signature import CallableSignature


@dataclass(frozen=True)
class LinkedFunction:
    """One library export, preserving its C++ signature separately from its registration name."""

    name: str
    signature: CallableSignature

    @classmethod
    def create(cls, target, function: LinkableFunction) -> "LinkedFunction":
        """The export of a written host entry."""
        return cls(name=function.name, signature=function.signature)


__all__ = ["LinkedFunction"]
