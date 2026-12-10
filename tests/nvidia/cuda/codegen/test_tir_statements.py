"""TIR codegen emits dynamic bounds and long statement sequences."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tilefoundry import codegen as core_codegen
from tilefoundry import inspection, verifier
from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import math, tensor
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen


def test_loop_bounds_emit_variables() -> None:
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    variable = expr.Var(type=scalar, name="n")
    loop = core.For(
        induction_var=expr.Var(type=scalar, name="i"),
        start=expr.Constant(type=scalar, value=0),
        stop=variable,
        step=expr.Constant(type=scalar, value=1),
        body=core.Sequential(()),
    )
    context = codegen.Context()
    context.emit_node(loop)
    assert "i_1 < n_2" in context.source()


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
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    context.emit_node(loop)
    i, first = context.name_for(index), f"({context.name_for(row)} * 32)"
    last = f"({first} + 32)"
    header = context.source().splitlines()[0].strip()
    assert header == f"for (int {i} = {first}; {i} < (({last}) < (100) ? ({last}) : (100)); {i} += 1) {{"


@pytest.mark.parametrize(
    ("op", "least", "divisor", "written"),
    [
        (expr.DimFloorDiv, 0, 2, "({k} / 2)"),
        (expr.DimMod, 0, 2, "({k} % 2)"),
        (expr.DimFloorDiv, -1, 2, "tilefoundry::floor_div({k}, 2)"),
        (expr.DimMod, -1, 2, "tilefoundry::floor_mod({k}, 2)"),
        (expr.DimFloorDiv, 0, -2, "tilefoundry::floor_div({k}, -2)"),
    ],
)
def test_division_rounds_as_the_ir(op, least, divisor, written) -> None:
    """C's `/` and `%` truncate, so a loop bound uses them only where truncating is flooring."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    k, index = expr.Var(type=scalar, name="k"), expr.Var(type=scalar, name="i")
    k.attach_metadata(expr.RangeMetadata(least, 8))
    loop = core.For(
        induction_var=index,
        start=expr.Constant(type=scalar, value=0),
        stop=expr.Call(type=scalar, target=op(), args=(k, expr.Constant(type=scalar, value=divisor))),
        step=expr.Constant(type=scalar, value=1),
        body=core.Sequential(()),
    )
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    context.emit_node(loop)
    i, stop = context.name_for(index), written.format(k=context.name_for(k))
    header = context.source().splitlines()[0].strip()
    assert header == f"for (int {i} = 0; {i} < {stop}; {i} += 1) {{"


def test_arithmetic_past_int_counts_in_int64() -> None:
    """A sum an `int` cannot hold is computed in `int64_t`, and so is the loop it bounds."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    k, index = expr.Var(type=scalar, name="k"), expr.Var(type=scalar, name="i")
    k.attach_metadata(expr.RangeMetadata(0, 2**31))
    loop = core.For(
        induction_var=index,
        start=expr.Constant(type=scalar, value=0),
        stop=expr.Call(type=scalar, target=expr.DimAdd(), args=(k, expr.Constant(type=scalar, value=1))),
        step=expr.Constant(type=scalar, value=1),
        body=core.Sequential(()),
    )
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    context.emit_node(loop)
    i, k = context.name_for(index), context.name_for(k)
    header = context.source().splitlines()[0].strip()
    assert header == f"for (int64_t {i} = 0; {i} < (static_cast<int64_t>({k}) + 1); {i} += 1) {{"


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


@pytest.mark.parametrize(
    ("op", "dividend", "divisor"),
    [
        (expr.DimMod, leaf(expr.DType.i32, -(2**31)), -1),
        (expr.DimMod, leaf(expr.DType.i64, -(2**63)), -1),
        (expr.DimFloorDiv, leaf(expr.DType.i32, -(2**31)), -1),
        (expr.DimFloorDiv, leaf(expr.DType.u32, 3, (0, 8)), -2),
        (expr.DimFloorDiv, leaf(expr.DType.i64, 1), -(2**63)),
        (expr.DimMod, leaf(expr.DType.i64, 1), -(2**63)),
    ],
    ids=[
        "int-mod-minus-one",
        "int64-mod-minus-one",
        "quotient-past-int",
        "unsigned",
        "by-int64-min",
        "mod-by-int64-min",
    ],
)
def test_division_computes_the_ir_value(tmp_path, op, dividend, divisor) -> None:
    """The written division gives the IR's value, without a C++ quotient it cannot hold."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    (k, held), by = dividend, expr.Constant(type=scalar, value=divisor)
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    node = expr.Call(type=scalar, target=op(), args=(k, by))
    written = core_codegen.render_scalar_expr(node, context)
    value = held // divisor if op is expr.DimFloorDiv else held % divisor
    holds_on_host(tmp_path, context, [dividend], f"static_assert({written} == {value}LL);\n")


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
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    written = core_codegen.render_scalar_expr(node, context)
    holds_on_host(tmp_path, context, leaves, f"static_assert(({written}) == {str(holds).lower()});\n")


def test_constant_past_i64_is_refused() -> None:
    """A dimension is an `i64`; a constant past one has no signed literal and is not written."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(ValueError, match="past the i64 a dimension is"):
        core_codegen.render_scalar_expr(expr.Constant(type=scalar, value=2**63), context)


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        (leaf(expr.DType.i64, 2**32 + 3, (0, 2**40)), 10, 1),
        (2**63 - 10, 2**63 - 1, 4),
        (-3, leaf(expr.DType.u32, 5, (0, 8)), 1),
        (0, -(2**63), 1),
        (-(2**31), -(2**31) + 1, leaf(expr.DType.u32, 2**31, (1, 2**32))),
    ],
    ids=["start-past-int", "last-step-past-int64", "unsigned-stop", "stop-int64-min", "step-past-int"],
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
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    context.emit_node(loop)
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


def test_long_sequence_emits_statements() -> None:
    type_ = types.TensorType.from_scalar(expr.DType.f32, storage=expr.StorageKind.RMEM)
    statements = tuple(
        core.LetStmt(
            expr.Var(name=f"value_{i}", type=type_), expr.Call(memory.AllocTensor(tensor_type=type_), (), type=type_)
        )
        for i in range(1000)
    )
    mesh = types.Mesh((types.Topology("thread", 32),), layout=types.Layout((32,), (1,)))
    binding = expr.Var(name="thread", type=types.TensorType.from_scalar(expr.DType.i64, storage=expr.StorageKind.RMEM))
    function = core.PrimFunction(
        name="sequence",
        params=(),
        body=core.Sequential((core.MeshScope(mesh, binding, core.Sequential(statements)),)),
        target=cuda.Target("nvidia.h200_sxm"),
        output_count=0,
    )
    module = core.Module(name="LongSequence", functions=(function,))
    printed = inspection.as_script(module)
    assert printed.count("T.alloc_tensor(") == 1000
    verifier.verify_module(module)
    context = codegen.Context(target=module.functions[0].target)
    context.emit_node(module.functions[0].body)
    assert context.source()


@pytest.mark.parametrize("homogeneous,dynamic", [(True, False), (True, True), (False, False)])
def test_tuple_binding_emits_one_variable(homogeneous, dynamic):
    first = expr.Constant(1, type=types.TensorType.from_scalar(expr.DType.i64))
    second = expr.Constant(2 if homogeneous else 2.5, type=types.TensorType.from_scalar(expr.DType.i64 if homogeneous else expr.DType.f32))
    values = expr.Tuple((first, second), type=types.TupleType((first.type, second.type)))
    held = expr.Var("choices", type=values.type)
    index = expr.Var("index", type=first.type) if dynamic else expr.Constant(0, type=first.type)
    selected = expr.Var("selected", type=first.type)
    context = codegen.Context(target=cuda.Target("nvidia.h200_sxm"))
    context.emit_node(core.Sequential((
        core.LetStmt(held, values),
        core.LetStmt(selected, expr.Call(tensor.TupleGetItem(), (held, index), type=selected.type)),
    )))
    declaration, selection = context.source().strip().splitlines()
    name = context.name_for(held)
    if homogeneous:
        assert declaration == f"cute::array<decltype(1), 2> {name}{{1, 2}};"
    else:
        assert declaration == f"auto {name} = cute::make_tuple(1, 2.5);"
    chosen = f"{name}[{context.name_for(index)}]" if dynamic else f"cute::get<0>({name})"
    assert selection == f"auto {context.name_for(selected)} = {chosen};"
