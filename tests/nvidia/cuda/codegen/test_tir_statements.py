"""CUDA scalar emission at runtime integer limits, checked by the host compiler."""

import operator
import shutil
import subprocess
from pathlib import Path

import pytest

from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import math
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen


def test_loop_bounds_emit_dimension_arithmetic() -> None:
    """A bound computed from a dimension, like a CTA's own row range, is written as C arithmetic.

    The row is one of four, so every value fits an `int` and the loop counts in one.
    """
    scalar = types.TensorType.from_scalar(expr.DType.i64)

    def constant(value):
        return expr.Constant(type=scalar, value=value)

    def dim(op, *args):
        return expr.Call(type=scalar, target=op(), args=args)

    row, index = expr.Var(type=scalar, name="row"), expr.Var(type=scalar, name="i")
    row.attach_metadata(expr.RangeMetadata(0, 4))
    start = dim(expr.DimMul, row, constant(32))
    loop = core.For(
        induction_var=index,
        start=start,
        stop=dim(expr.DimMin, dim(expr.DimAdd, start, constant(32)), constant(100)),
        step=constant(1),
        body=core.Sequential(()),
    )
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
    i, first = context.name_for(index), f"({context.name_for(row)} * 32)"
    last = f"({first} + 32)"
    header = context.source().splitlines()[0].strip()
    assert header == f"for (int {i} = {first}; {i} < (({last}) < (100) ? ({last}) : (100)); {i} += 1) {{"


HOST_INCLUDE = Path(__file__).resolve().parents[4] / "src/tilefoundry/runtime/include"
HOST_TYPES = {expr.DType.i32: "int", expr.DType.i64: "long long", expr.DType.u32: "unsigned int"}


def leaf(dtype, value, bounds=None):
    """A scalar of *dtype* holding *value* at run time, with stored *bounds* when given."""
    var = expr.Var(type=types.TensorType.from_scalar(dtype), name="k")
    if bounds is not None:
        var.attach_metadata(expr.RangeMetadata(*bounds))
    return var, value


def holds_on_host(tmp_path, context, leaves, checks: str) -> None:
    """*checks* hold when the host compiler evaluates them, each leaf a constant of its type.

    A constant evaluation that meets undefined behaviour, such as a signed overflow
    or a quotient its type cannot hold, does not compile, nor does a literal that no
    signed type holds, which GCC and Clang would otherwise read each their own way.
    """
    if shutil.which("c++") is None:
        pytest.skip("the check is a host compile")
    declared = "".join(
        f"constexpr {HOST_TYPES[var.type.dtype]} {context.name_for(var)} = "
        f"static_cast<{HOST_TYPES[var.type.dtype]}>({value + 1}LL - 1);\n"
        for var, value in leaves
    )
    source = tmp_path / "check.cpp"
    source.write_text(
        f"#include <cstdint>\n#include <tilefoundry/runtime/cpu/integer.h>\n{declared}{checks}"
    )
    proc = subprocess.run(
        ["c++", "-std=c++17", "-pedantic-errors", "-fsyntax-only", f"-I{HOST_INCLUDE}", str(source)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, source.read_text() + proc.stderr


IR_STEPS = {
    expr.DimFloorDiv: operator.floordiv,
    expr.DimMod: operator.mod,
    expr.DimSub: operator.sub,
}


@pytest.mark.parametrize(
    ("op", "lhs", "rhs"),
    [
        (expr.DimMod, leaf(expr.DType.i32, -(2**31)), -1),
        (expr.DimMod, leaf(expr.DType.i64, -(2**63)), -1),
        (expr.DimFloorDiv, leaf(expr.DType.i32, -(2**31)), -1),
        (expr.DimFloorDiv, leaf(expr.DType.u32, 3, (0, 8)), -2),
        (expr.DimFloorDiv, leaf(expr.DType.i64, 1), -(2**63)),
        (expr.DimMod, leaf(expr.DType.i64, 1), -(2**63)),
        (expr.DimFloorDiv, leaf(expr.DType.i64, -7), leaf(expr.DType.i64, 2)),
        (expr.DimSub, leaf(expr.DType.i32, 1, (0, 8)), leaf(expr.DType.u32, 3, (0, 8))),
    ],
    ids=[
        "int-mod-minus-one",
        "int64-mod-minus-one",
        "quotient-past-int",
        "unsigned",
        "by-int64-min",
        "mod-by-int64-min",
        "symbolic-divisor",
        "unsigned-right",
    ],
)
def test_arithmetic_computes_the_ir_value(tmp_path, op, lhs, rhs) -> None:
    """The written step gives the IR's value, without a C++ value its type cannot hold.

    A quotient by a divisor that is not one constant has no range, so the step counts in
    `int64_t`. An unsigned right operand is cast as a left one is, so an `int` step stays signed.
    """
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    right, held = rhs if isinstance(rhs, tuple) else (expr.Constant(type=scalar, value=rhs), rhs)
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    node = expr.Call(type=scalar, target=op(), args=(lhs[0], right))
    written = context.scalar(node)
    leaves = [lhs] + ([rhs] if isinstance(rhs, tuple) else [])
    value = IR_STEPS[op](lhs[1], held)
    holds_on_host(tmp_path, context, leaves, f"static_assert({written} == {value}LL);\n")


@pytest.mark.parametrize(
    ("kind", "lhs", "rhs", "holds"),
    [
        (expr.BinaryKind.LT, leaf(expr.DType.u32, 3, (0, 8)), -1, False),
        (expr.BinaryKind.GT, leaf(expr.DType.u32, 2**32 - 1), leaf(expr.DType.i32, -1), True),
    ],
    ids=["unsigned-against-negative", "unsigned-past-int"],
)
def test_comparison_compares_the_ir_values(tmp_path, kind, lhs, rhs, holds) -> None:
    """A signed and an unsigned operand compare by value, as the IR's integers do."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    leaves = [lhs] + ([rhs] if isinstance(rhs, tuple) else [])
    right = rhs[0] if isinstance(rhs, tuple) else expr.Constant(type=scalar, value=rhs)
    flag = types.TensorType.from_scalar(expr.DType.bool)
    node = expr.Call(type=flag, target=math.Binary(kind=kind), args=(lhs[0], right))
    context = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm")).context()
    written = context.scalar(node)
    holds_on_host(tmp_path, context, leaves, f"static_assert(({written}) == {str(holds).lower()});\n")


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        (leaf(expr.DType.i64, 2**32 + 3, (0, 2**40)), 10, 1),
        (-3, leaf(expr.DType.u32, 5, (0, 8)), 1),
        (-(2**31), -(2**31) + 1, leaf(expr.DType.u32, 2**31, (1, 2**32))),
    ],
    ids=[
        "start-past-int",
        "unsigned-stop",
        "step-past-int",
    ],
)
def test_loop_runs_the_rounds_of_the_ir(tmp_path, start, stop, step) -> None:
    """The written loop runs as many rounds as `range` over the same values, as the IR's does."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    bounds = [
        bound if isinstance(bound, tuple) else (expr.Constant(type=scalar, value=bound), bound)
        for bound in (start, stop, step)
    ]
    loop = core.For(
        induction_var=expr.Var(type=scalar, name="i"),
        start=bounds[0][0],
        stop=bounds[1][0],
        step=bounds[2][0],
        body=core.Sequential(()),
    )
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
    header = context.source().splitlines()[0].strip()
    rounds = len(range(*(value for _, value in bounds)))
    leaves = [bound for bound in bounds if isinstance(bound[0], expr.Var)]
    holds_on_host(
        tmp_path,
        context,
        leaves,
        f"constexpr long long rounds() {{ long long n = 0; {header} ++n; }} return n; }}\n"
        f"static_assert(rounds() == {rounds});\n",
    )
