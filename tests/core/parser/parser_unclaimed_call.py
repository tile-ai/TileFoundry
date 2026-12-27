"""A call to a name nothing defines."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="refused", target=cpu.Target())
class UnclaimedCall:
    @func
    def refused(a: Tensor[(2, 4), "bf16"]) -> Tensor[(2, 4), "bf16"]:
        return no_such_helper(a)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: unsupported call 'no_such_helper' (1 positional, no keywords) (role 'return_value') at {{.*}}/parser_unclaimed_call.py:[[# @LINE - 3]]:16
