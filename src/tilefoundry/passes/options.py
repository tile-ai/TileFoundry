"""The options every pass is created with."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Options:
    """Whether lowering writes function bodies, or leaves each launched one empty."""

    lower: bool = True


__all__ = ["Options"]
