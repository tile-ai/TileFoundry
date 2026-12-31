# RUN: not as_script %s:BranchValue 2>&1 | filecheck %s
# RUN: not as_script %s:BranchAllocation 2>&1 | filecheck %s

# CHECK: {{^}}VerifyError: Var: local is used outside the scope that binds it{{$}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class BranchValue:
    @prim_func
    def run():
        if True:
            local = 0
        escaped = local


@module(entry="run", target=cpu.Target())
class BranchAllocation:
    @prim_func
    def run():
        if True:
            local = T.alloc_tensor(Tensor[(), "i32", "rmem"])
        escaped = local
