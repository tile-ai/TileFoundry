"""The storage allocation statement."""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry.ir import expr

from .stmt import Stmt


@dataclass(unsafe_hash=True)
class Allocate(Stmt):
    """Declare storage for *var* using its tensor type."""

    var: expr.Var


__all__ = ["Allocate"]
