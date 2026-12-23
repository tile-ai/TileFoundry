"""TIR codegen emits dynamic bounds and long statement sequences."""

import operator
import re
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent, indent

import pytest

from tilefoundry import analysis, cli, inspection, verifier
from tilefoundry import codegen as core_codegen
from tilefoundry.ir import core, expr, types
from tilefoundry.ir import dim as ir_dim
from tilefoundry.ir.hir import math, tensor
from tilefoundry.ir.tir import memory
from tilefoundry.schedule import finalize
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen

FIXTURES = Path(__file__).parents[1] / "fixtures"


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
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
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
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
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
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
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
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
    i, k = context.name_for(index), context.name_for(k)
    header = context.source().splitlines()[0].strip()
    assert header == f"for (int64_t {i} = 0; {i} < (static_cast<int64_t>({k}) + 1); {i} += 1) {{"


def test_an_integer_binary_is_the_dimension_arithmetic_dim_range_reads() -> None:
    """A rank-0 integer ``Binary`` floor-divides: ``dim_range`` reads it as a ``DimFloorDiv``."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    k = expr.Var(type=scalar, name="k")
    two = expr.Constant(type=scalar, value=2)
    node = expr.Call(type=scalar, target=math.Binary(kind=expr.BinaryKind.FLOOR_DIV), args=(k, two))
    context = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm")).context()
    written = context.scalar(node)
    assert written == f"tilefoundry::floor_div(static_cast<int64_t>({context.name_for(k)}), 2)"


def kernel_source(module) -> str:
    """The source every CUDA function of *module* writes, in order."""
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    bodies = []
    for function in module.functions:
        if isinstance(function.target, cuda.Target):
            context = emitter.context()
            emitter.visit(function.body, context)
            bodies.append(context.source())
    return "".join(bodies)


def test_a_lowered_loop_index_keeps_the_range_of_its_hir_index() -> None:
    """The ring slot of row ``i`` of ``range(4)`` is ``i % 3``, which truncates as it floors."""
    module = cli.load_authored_ir(f"{FIXTURES / 'passes/sync_staged_kept.py'}:CopyInInnerLoop")
    lowered = finalize(
        analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory", "sync"))
    )
    assert re.search(r"ring_stages_\d+\[\(i_\d+ % 3\)\]", kernel_source(lowered))


def test_a_lowered_loop_of_no_round_has_no_range() -> None:
    """Type inference records no range for an index that takes no value, and lowering adds none."""
    module = cli.load_authored_ir(f"{FIXTURES / 'codegen/no_round.py'}:NoRound")
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()), analysis=("memory", "sync")
    )
    indices = []

    class Loops(core.StmtVisitor):
        def visit_For(self, stmt, ctx=None):
            indices.append(stmt.induction_var)
            self.generic_visit(stmt, ctx)

    Loops().visit(finalize(result).lookup(result.function.name).body)
    _, inner = indices
    assert inner.metadata == ()


def test_a_written_loop_index_has_the_range_of_its_bounds() -> None:
    """The ring slot of row ``3i + j`` is ``(3i + j) % 2`` over two loops written in TIR."""
    module = cli.load_authored_ir(f"{FIXTURES / 'codegen/row_ring.py'}:RowRing")
    assert re.search(r"ring_stages_\d+\[\(\(\(i_\d+ \* 3\) \+ j_\d+\) % 2\)\]", kernel_source(module))


def test_a_loop_to_a_run_time_extent_counts_in_int() -> None:
    """A run-time extent has the range its type states, 1 to 255, so a loop to it counts in int."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    x = expr.Var(type=types.TensorType.from_shape((expr.DimVar("S", 1, 255),), expr.DType.f32), name="x")
    index = expr.Var(type=scalar, name="i")
    loop = core.For(
        induction_var=index,
        start=expr.Constant(type=scalar, value=0),
        stop=core.ShapeOf(param=x, axis=0),
        step=expr.Constant(type=scalar, value=128),
        body=core.Sequential(()),
    )
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(loop, context)
    i = context.name_for(index)
    header = context.source().splitlines()[0].strip()
    assert header.startswith(f"for (int {i} = 0; {i} < ") and header.endswith(f"; {i} += 128) {{")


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


def test_constant_past_i64_is_refused() -> None:
    """A dimension is an `i64`; a constant past one has no signed literal and is not written."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    with pytest.raises(ValueError, match="past the i64 a dimension is"):
        context.scalar(expr.Constant(type=scalar, value=2**63))


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        (leaf(expr.DType.i64, 2**32 + 3, (0, 2**40)), 10, 1),
        (2**31 - 10, 2**31 - 1, 4),
        (2**63 - 10, 2**63 - 1, 4),
        (-3, leaf(expr.DType.u32, 5, (0, 8)), 1),
        (0, -(2**63), 1),
        (-(2**31), -(2**31) + 1, leaf(expr.DType.u32, 2**31, (1, 2**32))),
    ],
    ids=[
        "start-past-int",
        "last-step-past-int",
        "last-step-past-int64",
        "unsigned-stop",
        "stop-int64-min",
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


def test_long_sequence_emits_statements() -> None:
    type_ = types.TensorType.from_scalar(expr.DType.f32, storage=expr.StorageKind.RMEM)
    statements = tuple(
        core.Allocate(expr.Var(name=f"value_{i}", type=type_))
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
    emitter = codegen.CudaEmitter(target=module.functions[0].target)
    context = emitter.context()
    emitter.visit(module.functions[0].body, context)
    assert context.source()


@pytest.mark.parametrize("homogeneous,dynamic", [(True, False), (True, True), (False, False)])
def test_tuple_binding_emits_one_variable(homogeneous, dynamic):
    first = expr.Constant(1, type=types.TensorType.from_scalar(expr.DType.i64))
    second = expr.Constant(2 if homogeneous else 2.5, type=types.TensorType.from_scalar(expr.DType.i64 if homogeneous else expr.DType.f32))
    values = expr.Tuple((first, second), type=types.TupleType((first.type, second.type)))
    held = expr.Var("choices", type=values.type)
    index = expr.Var("index", type=first.type) if dynamic else expr.Constant(0, type=first.type)
    selected = expr.Var("selected", type=first.type)
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(core.Sequential((
        core.LetStmt(held, values),
        core.LetStmt(selected, expr.Call(tensor.TupleGetItem(), (held, index), type=selected.type)),
    )), context)
    declaration, selection = context.source().strip().splitlines()
    name = context.name_for(held)
    if homogeneous:
        assert declaration == f"auto {name} = cute::array<decltype(1), 2>{{1, 2}};"
    else:
        assert declaration == f"auto {name} = cute::make_tuple(1, 2.5);"
    chosen = f"{name}[{context.name_for(index)}]" if dynamic else f"cute::get<0>({name})"
    assert selection == f"auto {context.name_for(selected)} = {chosen};"


def test_a_mesh_coordinate_binds_a_scalar_its_reader_reads(tmp_path) -> None:
    """The coordinate and dimension arithmetic produce scalar declarations."""
    path = tmp_path / "coordinate.py"
    path.write_text(dedent("""\
        from tilefoundry.dsl import *
        from tilefoundry.target import cpu
        from tilefoundry_nvidia import cuda

        @module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
        class Coordinate:
            @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
            def device():
                with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
                    for k in range(2):
                        k2 = 1 - k

            @prim_func(target=cpu.Target(), output_count=0)
            def host():
                launch(device, grid=(1, 1, 1), block=(32, 1, 1))
        """))
    module = cli.load_authored_ir(f"{path}:Coordinate")
    (scope,) = module.lookup("device").body.body
    index = types.TensorType.from_umat_scalar()
    unit = expr.Var("unit", type=index)
    coordinate = expr.Call(ir_dim.MeshCoord(mesh=scope.mesh), (ir_dim.i64_const(0),), type=index)
    elements = tuple(expr.Constant(i + 1, type=index) for i in range(32))
    values = expr.Tuple(elements, type=types.TupleType((index,) * len(elements)))
    held = expr.Var("choices", type=values.type)
    selected = expr.Var("selected", type=index)
    scope.body = core.Sequential((
        core.LetStmt(unit, coordinate),
        core.LetStmt(held, values),
        core.LetStmt(selected, expr.Call(tensor.TupleGetItem(), (held, unit), type=index)),
        *scope.body.body,
    ))
    source = core_codegen.link_module(
        core_codegen.build_module(module), workdir=tmp_path / "linked", name=module.name
    ).source
    coordinate = re.search(r"auto (unit_\d+) = cute::get<0>\(cute::flatten\(tilefoundry::mesh_coords\(", source)
    assert coordinate is not None
    assert re.search(rf"auto selected_\d+ = choices_\d+\[{coordinate[1]}\];", source)
    assert re.search(r"auto k2_\d+ = \(1 - k_\d+\);", source)


def test_authored_mesh_coordinate_and_arithmetic_are_scalar_loop_bounds(tmp_path) -> None:
    path = tmp_path / "coordinate_bounds.py"
    path.write_text(dedent("""\
        from tilefoundry.dsl import *
        from tilefoundry.target import cpu
        from tilefoundry_nvidia import cuda

        @module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
        class CoordinateBounds:
            @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
            def device():
                with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
                    unit = thread.lane
                    for i in range(unit, 40):
                        pass
                    k = unit * 2
                    for j in range(k, 80):
                        pass

            @prim_func(target=cpu.Target(), output_count=0)
            def host():
                launch(device, grid=(1, 1, 1), block=(32, 1, 1))
        """))
    module = cli.load_authored_ir(f"{path}:CoordinateBounds")
    source = core_codegen.link_module(
        core_codegen.build_module(module), workdir=tmp_path / "linked", name=module.name
    ).source
    loops = [line.strip() for line in source.splitlines() if line.strip().startswith("for (")]
    assert len(loops) == 2
    assert re.search(r" = unit_\d+; .* < 40;", loops[0])
    assert re.search(r" = k_\d+; .* < 80;", loops[1])
    assert "(0)" not in source


@pytest.mark.parametrize(
    "bindings",
    (
        "first = T.ptr_of(held[6:8, :])",
        """\
last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ warp.lane), (32, 1)))
pair = (last, last)
alias = pair
chosen = alias[1]
first = T.ptr_of(chosen)""",
    ),
    ids=("bound-pointer", "tuple-alias"),
)
def test_a_view_through_a_binding_respects_its_register_window(tmp_path, bindings):
    path = tmp_path / "window.py"
    path.write_text(dedent("""\
        from tilefoundry.dsl import *
        from tilefoundry_nvidia import cuda

        @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
        def window():
            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as warp:
                held = T.alloc_tensor(Tensor[(8, 32), "f32", ((8, 32 @ warp.lane), (32, 1)), "rmem"])
        """) + indent(bindings, "        ") + "\n"
        + '        rows = T.tensor_view(first, layout=((4, 32 @ warp.lane), (32, 1)), shape=(4, 32))\n'
    )
    function = cli.load_namespace(str(path))[0]["window"]
    verifier.verify_prim_function(function)
    emitter = codegen.CudaEmitter(target=function.target)
    context = emitter.context()
    with pytest.raises(NotImplementedError) as refused:
        emitter.visit(function.body, context)
    assert str(refused.value) == (
        "a view of shape (4, 32) over the registers at (6, 0) does not lie within "
        "its base of shape (8, 32)."
    )


LEAST_I64 = "(-9223372036854775807LL - 1)"


def test_a_tuple_writes_the_least_i64_as_a_literal_it_has() -> None:
    """No signed type has the positive literal the least `i64` negates, so it is one less."""
    scalar = types.TensorType.from_scalar(expr.DType.i64)
    values = expr.Tuple(
        (expr.Constant(-(2**63), type=scalar), expr.Constant(1, type=scalar)),
        type=types.TupleType((scalar, scalar)),
    )
    held = expr.Var("choices", type=values.type)
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(core.LetStmt(held, values), context)
    declared = f"auto {context.name_for(held)} = cute::array<decltype({LEAST_I64}), 2>"
    assert context.source().strip() == f"{declared}{{{LEAST_I64}, 1}};"


def test_a_fill_writes_the_least_i64_as_a_literal_it_has() -> None:
    """An `i64` element takes every `i64` value, the least written as for any constant."""
    element = types.TensorType.from_scalar(expr.DType.i64, storage=expr.StorageKind.RMEM)
    held, binding = expr.Var(name="held", type=element), expr.Var(name="thread", type=element)
    least = expr.Constant(-(2**63), type=types.TensorType.from_scalar(expr.DType.i64))
    body = core.Sequential((
        core.Allocate(held),
        core.Evaluate(memory.Fill(), (held, least)),
    ))
    mesh = types.Mesh((types.Topology("thread", 32),), layout=types.Layout((32,), (1,)))
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    emitter.visit(core.MeshScope(mesh, binding, body), context)
    assert f"[]() {{ return {LEAST_I64}; }});" in context.source()
