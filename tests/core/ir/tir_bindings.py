# RUN: not as_script %s:NestedAllocation 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:AllocationArgument 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:BareAllocation 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:ExtraAllocationArgument 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not as_script %s:WrongAllocationKeyword 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not as_script %s:MissingAllocationArgument 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not verify %s:AllocateUmat 2>&1 | filecheck %s --check-prefix=UMAT
# RUN: not verify %s:AliasTensor 2>&1 | filecheck %s --check-prefix=ALIAS
# RUN: not verify %s:AliasScalar 2>&1 | filecheck %s --check-prefix=ALIAS
# RUN: not verify %s:ZeroStep 2>&1 | filecheck %s --check-prefix=ZERO
# RUN: not verify %s:NegativeStep 2>&1 | filecheck %s --check-prefix=NEGATIVE

# PLACEMENT: {{^}}ParseError: {{.*}}entire right-hand side of an assignment
# ARITY: {{^}}ParseError: {{.*}}one tensor type argument, positional or tensor_type=
# UMAT: {{^}}VerifyError: {{.*}}storage=umat
# ALIAS: {{^}}VerifyError: {{.*}}cannot alias a stored tensor Var
# ZERO: {{^}}VerifyError: {{.*}}For.step must be at least 1, got 0{{$}}
# NEGATIVE: {{^}}VerifyError: {{.*}}For.step must be at least 1, got -1{{$}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class NestedAllocation:
    @prim_func
    def run():
        ptr = T.ptr_of(T.alloc_tensor(Tensor[(), "f32", "rmem"]))


@module(entry="run", target=cpu.Target())
class AllocationArgument:
    @prim_func
    def run():
        T.fill(T.alloc_tensor(Tensor[(), "f32", "rmem"]), 0.0)


@module(entry="run", target=cpu.Target())
class BareAllocation:
    @prim_func
    def run():
        T.alloc_tensor(Tensor[(), "f32", "rmem"])


@module(entry="run", target=cpu.Target())
class ExtraAllocationArgument:
    @prim_func
    def run():
        x = T.alloc_tensor(Tensor[(), "f32", "rmem"], 1)


@module(entry="run", target=cpu.Target())
class WrongAllocationKeyword:
    @prim_func
    def run():
        x = T.alloc_tensor(shape=Tensor[(), "f32", "rmem"])


@module(entry="run", target=cpu.Target())
class MissingAllocationArgument:
    @prim_func
    def run():
        x = T.alloc_tensor()


@module(entry="run", target=cpu.Target())
class AllocateUmat:
    @prim_func
    def run():
        value = T.alloc_tensor(Tensor[(), "f32", "umat"])


@module(entry="run", target=cpu.Target())
class AliasTensor:
    @prim_func
    def run():
        held = T.alloc_tensor(Tensor[(4,), "f32"])
        alias = held


@module(entry="run", target=cpu.Target())
class AliasScalar:
    @prim_func
    def run():
        held = T.alloc_tensor(Tensor[(), "f32", "rmem"])
        alias = held


@module(entry="run", target=cpu.Target())
class ZeroStep:
    @prim_func
    def run():
        for i in range(0, 4, 0):
            pass


@module(entry="run", target=cpu.Target())
class NegativeStep:
    @prim_func
    def run():
        for i in range(0, 4, -1):
            pass
