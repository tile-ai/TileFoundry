"""A function's source declaration and definition before linking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LinkableFunction:
    """One lowered function's pre-link source, in both of its positions.

    ``name`` is the function's IR name. ``declaration`` is what a caller has
    to see and ``definition`` is the implementation.
    """

    name: str
    declaration: str
    definition: str


__all__ = ["LinkableFunction"]
