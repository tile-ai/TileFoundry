"""Emit one lowered ANE entry: walk its statements into passes, then frame the descriptors."""

from collections.abc import Mapping
from dataclasses import replace

from tilefoundry import codegen, services
from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core, dim, expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, program

ENGINE_MESH = (("engine", 1),)


def index_value(value):
    """Read an integer operand after binding the enclosing loop coordinates."""
    fixed = expr.static_dim_value(value)
    if fixed is None:
        fixed = expr.static_dim_value(services.normalize_dim(value))
    if fixed is None:
        raise ValueError("ANE descriptor coordinates require a statically known integer")
    return fixed


def view_binding(value: expr.Expr) -> tuple[expr.Expr, int]:
    """The source tensor and byte address of a bound view.

    A view over a slice names that slice's first element, so the DMA programs
    the displacement of the window instead of the tensor base. An SMEM view at a
    constant offset is an allocation; the offset is its L2 byte base.
    """
    if isinstance(value, expr.Var):
        if not isinstance(value.type, types.TensorType):
            raise ValueError("ANE bound view source must be a tensor")
        return value, 0
    if not isinstance(value, expr.Call) or not isinstance(value.target, memory.TensorView):
        raise ValueError("ANE view expression is not decoded yet")
    if len(value.args) != 1:
        raise ValueError("TensorView must have exactly one pointer operand")
    pointer, = value.args
    if isinstance(pointer, expr.Constant):
        if (isinstance(value.type, types.TensorType)
                and value.type.storage is expr.StorageKind.SMEM
                and type(pointer.value) is int):
            return value, pointer.value
        raise ValueError("ANE integer TensorView allocation is not decoded yet")
    if not isinstance(pointer, expr.Call) or not isinstance(pointer.target, memory.PtrOf):
        raise ValueError("ANE view pointer expression is not decoded yet")
    if len(pointer.args) != 1:
        raise ValueError("PtrOf must have exactly one tensor operand")
    window = pointer.args[0]
    if isinstance(window, expr.Var):
        if not isinstance(window.type, types.TensorType):
            raise ValueError("PtrOf input must be a tensor")
        return window, 0
    if not isinstance(window, expr.Call) or not isinstance(window.target, tensor.Slice):
        raise ValueError("ANE view window expression is not decoded yet")
    if len(window.args) != 2:
        raise ValueError("Slice must have a tensor and a starts tuple")
    source, starts = window.args
    if not isinstance(source, expr.Var) or not isinstance(source.type, types.TensorType):
        raise ValueError("ANE slice source expression is not decoded yet")
    layout = source.type.layout
    if not isinstance(layout, types.Layout):
        raise ValueError("ANE slice layout is not decoded yet")
    value_dtype = source.type.dtype.value_dtype
    if value_dtype is not expr.DType.f16:
        raise ValueError("ANE slice address requires an fp16 tensor")
    rank = len(source.type.shape)
    if (not isinstance(starts, expr.Tuple) or len(starts.elements) != rank
            or len(layout.strides) != rank
            or len(window.target.sizes) != rank or len(window.target.strides) != rank):
        raise ValueError("Slice starts, sizes, strides and layout axes must match the tensor rank")
    total = 0
    for axis, begin in enumerate(starts.elements):
        start = index_value(begin)
        if start < 0:
            raise ValueError("Slice starts must be non-negative integer constants")
        step = expr.static_dim_value(layout.strides[axis])
        extent = expr.static_dim_value(source.type.shape[axis])
        size = expr.static_dim_value(window.target.sizes[axis])
        stride = expr.static_dim_value(window.target.strides[axis])
        if None in (step, extent, size, stride):
            raise ValueError("ANE dynamic slice geometry is not decoded yet")
        if size < 0 or stride <= 0:
            raise ValueError("Slice sizes must be non-negative and strides must be positive")
        if start >= extent or (size and start + (size - 1) * stride >= extent):
            raise ValueError(f"Slice window leaves source axis {axis}")
        total += start * step
    return source, total * (value_dtype.bit_width // 8)


class Operands(core.ExprCloner):
    def visit_Var(self, node, bindings):
        return bindings.get(id(node), node)


class Walker(core.StmtVisitor[None]):
    """Visit the statements of one entry, emitting each ``T.ane.*`` call as a pass."""

    def __init__(self, ctx: context.Context) -> None:
        self.ctx = ctx
        self.calls: list[expr.Call] = []
        self.bindings = {}

    def generic_visit(self, stmt, label) -> None:
        raise ValueError(f"{label}: cannot emit {type(stmt).__name__} as an ANE task descriptor")

    def visit_Sequential(self, stmt: core.Sequential, label: str) -> None:
        super().generic_visit(stmt, label)

    def visit_LetStmt(self, stmt: core.LetStmt, label: str) -> None:
        value = Operands().visit(stmt.value, self.bindings) if self.bindings else stmt.value
        var = stmt.var
        if self.bindings:
            var = replace(var, name=f"{var.name}@{len(self.ctx.addresses)}")
            self.bindings[id(stmt.var)] = var
        self.ctx.bind(var, *view_binding(value))

    def visit_For(self, stmt: core.For, label: str) -> None:
        """Issue one descriptor per scheduled instruction at its concrete tile address."""
        outer = self.bindings
        operands = Operands()
        start, stop, step = (index_value(operands.visit(bound, outer))
                             for bound in (stmt.start, stmt.stop, stmt.step))
        if step <= 0:
            raise ValueError(f"{label}: ANE loop step must be positive")
        for index in range(start, stop, step):
            self.bindings = {**outer, id(stmt.induction_var): dim.i64_const(index)}
            self.visit(stmt.body, label)
        self.bindings = outer

    def visit_MeshScope(self, stmt: core.MeshScope, label: str) -> None:
        if tuple((item.name, item.size) for item in stmt.mesh.topologies) != ENGINE_MESH:
            raise ValueError(f"{label}: expected one ANE engine in the mesh")
        super().generic_visit(stmt, label)

    def visit_Evaluate(self, stmt: core.Evaluate, label: str) -> None:
        if isinstance(stmt.callable, core.FunctionRef):
            raise ValueError(
                f"{label}: an H14 task descriptor cannot call {stmt.callable.qualified_name!r}"
            )
        args = tuple(self.bindings.get(id(arg), arg) for arg in stmt.args)
        call = expr.Call(stmt.callable, args, type=types.TupleType.Void)
        self.calls.append(call)


@codegen.register(target.Target, codegen.Role.EMIT, core.PrimFunction)
def emit(fn: core.PrimFunction, ctx: context.Context) -> None:
    label = f"{tilefoundry_target.summary(fn.target)} {fn.name}"
    if not isinstance(fn.target, target.Target) or fn.target.architecture.name != "apple_h14":
        raise ValueError(f"{label}: expected an H14 ANE target")
    if fn.specializations or fn.variants:
        raise ValueError(f"{label}: descriptor emission does not support specialization")
    if not 0 < fn.output_count < len(fn.params):
        raise ValueError(f"{label}: expected at least one output and one input parameter")
    inputs = {param for param in fn.params[:-fn.output_count] if not getattr(param, "is_const", False)}
    outputs = set(fn.params[-fn.output_count:])
    walker = Walker(ctx)
    walker.visit(fn.body, label)
    ctx.plan(walker.calls)
    for call in walker.calls:
        ctx.emit_call(call, label)
    moved = [(register, buffer) for transfer in ctx.transfers for register, buffer in transfer.items()]
    if {buffer for register, buffer in moved if register == context.RESULT} != outputs:
        which = "the output" if len(outputs) == 1 else "each output"
        raise ValueError(f"{label}: {which} must be written by T.ane.store or direct convolution")
    passes = [isa.splice(*parts) for parts in ctx.passes]
    raw = isa.TileDMASrc.tile_dma_src_raw_mode
    if any((buffer := transfer.get(context.SOURCE)) is not None and buffer not in inputs
           and (buffer not in outputs or raw.get(words.get(raw.addr, 0)) != 1)
           for transfer, words in zip(ctx.transfers, passes, strict=True)):
        raise ValueError(f"{label}: the schedule must read an input or a preceding output with a RAW dependency")


def build_context(
    fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None, *, defer_sparse: bool = False
) -> context.Context:
    """Emit the passes and retain their symbolic operands."""
    ctx = context.Context(constants, defer_sparse=defer_sparse)
    emit(fn, ctx)
    return ctx


def build_program(fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None) -> isa.Program:
    """The task descriptor stream of one lowered H14 entry."""
    ctx = build_context(fn, constants)
    return program.to_program(ctx.passes, estimated_cycles=ctx.estimated_cycles,
                              live_out=ctx.live_out, kernel_reuse=ctx.kernel_reuse, l2_aliases=ctx.l2_aliases)


__all__ = ["Walker", "build_context", "build_program", "view_binding"]
