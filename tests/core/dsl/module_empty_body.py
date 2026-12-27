"""A bare ``@module`` over an empty class body.

The refusal is the bare decorator's own, so it stays bare: a refused body never
becomes a Module, and has no Target to declare.
"""

from __future__ import annotations

from tilefoundry.dsl import *


@module
class _Empty:
    pass

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: @module '_Empty': empty class body; a Module must declare at least one @func / @prim_func, child Module, or orchestration method
