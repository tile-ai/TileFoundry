# RUN: not as_script %s:NestedAllocation 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:AllocationArgument 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:bare_allocation 2>&1 | filecheck %s --check-prefix=PLACEMENT
# RUN: not as_script %s:ExtraAllocationArgument 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not as_script %s:WrongAllocationKeyword 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not as_script %s:MissingAllocationArgument 2>&1 | filecheck %s --check-prefix=ARITY
# RUN: not as_script %s:AllocateUmat 2>&1 | filecheck %s --check-prefix=UMAT
# RUN: not as_script %s:AliasTensor 2>&1 | filecheck %s --check-prefix=ALIAS
# RUN: not as_script %s:AliasScalar 2>&1 | filecheck %s --check-prefix=ALIAS
# RUN: not as_script %s:ZeroStep 2>&1 | filecheck %s --check-prefix=ZERO
# RUN: not as_script %s:NegativeStep 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not roundtrip %s:ReusedVar 2>&1 | filecheck %s --check-prefix=FRESH
# RUN: not roundtrip %s:WrongLetType 2>&1 | filecheck %s --check-prefix=LET-TYPE
# RUN: not roundtrip %s:NonTensorAllocation 2>&1 | filecheck %s --check-prefix=ALLOC-TYPE
# RUN: not roundtrip %s:LeakedViewRecipe 2>&1 | filecheck %s --check-prefix=NON-IR

# PLACEMENT: {{^}}ParseError: {{.*}}entire right-hand side of an assignment
# ARITY: {{^}}ParseError: {{.*}}one tensor type argument, positional or tensor_type=
# UMAT: {{^}}VerifyError: {{.*}}storage=umat
# ALIAS: {{^}}VerifyError: {{.*}}cannot alias a stored tensor Var
# ZERO: {{^}}VerifyError: {{.*}}For.step must be at least 1, got 0{{$}}
# NEGATIVE: {{^}}VerifyError: {{.*}}For.step must be at least 1, got -1{{$}}
# FRESH: VerifyError: {{.*}}must use a fresh Var
# LET-TYPE: VerifyError: {{.*}}var.type {{.*}} != value.type
# ALLOC-TYPE: VerifyError: {{.*}}must have a TensorType
# NON-IR: VerifyError: {{.*}}non-IR node View

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, types
from tilefoundry.passes import transforms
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


@prim_func(output_count=0)
def bare_allocation():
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


def constructed(name, *statements, params=()):
    function = core.PrimFunction("run", params, core.Sequential(statements), target=cpu.Target())
    return core.Module(name, (function,), entry="run", target=function.target)


def reused_var():
    scalar = types.TensorType.from_scalar(DType.i64, storage=StorageKind.RMEM)
    var = expr.Var("v", type=scalar)
    value = expr.Constant(0, type=scalar)
    return constructed(
        "ReusedVar",
        core.Sequential((core.LetStmt(var, value),)),
        core.Sequential((core.LetStmt(var, value),)),
    )


ReusedVar = reused_var()

_REG = types.TensorType.from_scalar(DType.f32, storage=StorageKind.RMEM)
_SHARED = types.TensorType.from_scalar(DType.f32, storage=StorageKind.SMEM)

WrongLetType = constructed(
    "WrongLetType", core.LetStmt(expr.Var("v", type=_SHARED), expr.Constant(0.0, type=_REG))
)
NonTensorAllocation = constructed(
    "NonTensorAllocation", core.Allocate(expr.Var("buffer", type=types.TupleType.Void))
)


def leaked_recipe():
    tensor = types.TensorType.from_shape((4,), storage=StorageKind.RMEM)
    source = expr.Var("source", type=tensor)
    recipe = transforms.View(base=source, starts=(), sizes=(4,), type=tensor)
    return constructed(
        "LeakedViewRecipe", core.LetStmt(expr.Var("leaked", type=tensor), recipe), params=(source,)
    )


LeakedViewRecipe = leaked_recipe()
