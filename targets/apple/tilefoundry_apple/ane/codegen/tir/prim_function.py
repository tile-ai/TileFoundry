"""Emit one lowered ANE entry: walk its statements into passes, then frame the descriptors."""

from collections.abc import Mapping

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.codegen import context, program
from tilefoundry_apple.ane.ir import tir
from tilefoundry_apple.ane.isa import window_rules

ENGINE_MESH = (("engine", 1),)
FP16_BYTES = 2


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
    if source.type.dtype.value_dtype is not expr.DType.f16:
        raise ValueError("ANE slice address requires an fp16 tensor")
    rank = len(source.type.shape)
    if (not isinstance(starts, expr.Tuple) or len(starts.elements) != rank
            or len(layout.strides) != rank
            or len(window.target.sizes) != rank or len(window.target.strides) != rank):
        raise ValueError("Slice starts, sizes, strides and layout axes must match the tensor rank")
    total = 0
    for axis, begin in enumerate(starts.elements):
        if not isinstance(begin, expr.Constant):
            raise ValueError("ANE nonconstant slice start is not decoded yet")
        if type(begin.value) is not int or begin.value < 0:
            raise ValueError("Slice starts must be non-negative integer constants")
        step = expr.static_dim_value(layout.strides[axis])
        extent = expr.static_dim_value(source.type.shape[axis])
        size = expr.static_dim_value(window.target.sizes[axis])
        stride = expr.static_dim_value(window.target.strides[axis])
        if None in (step, extent, size, stride):
            raise ValueError("ANE dynamic slice geometry is not decoded yet")
        if size < 0 or stride <= 0:
            raise ValueError("Slice sizes must be non-negative and strides must be positive")
        if begin.value >= extent or (size and begin.value + (size - 1) * stride >= extent):
            raise ValueError(f"Slice window leaves source axis {axis}")
        total += begin.value * step
    return source, total * FP16_BYTES


class Walker(core.StmtVisitor[None]):
    """Visit the statements of one entry, emitting each ``T.ane.*`` call as a pass."""

    def __init__(self, ctx: context.Context) -> None:
        self.ctx = ctx
        self.calls: list[expr.Call] = []

    def generic_visit(self, stmt, label) -> None:
        raise ValueError(f"{label}: cannot emit {type(stmt).__name__} as an ANE task descriptor")

    def visit_Sequential(self, stmt: core.Sequential, label: str) -> None:
        super().generic_visit(stmt, label)

    def visit_LetStmt(self, stmt: core.LetStmt, label: str) -> None:
        self.ctx.bind(stmt.var, *view_binding(stmt.value))

    def visit_MeshScope(self, stmt: core.MeshScope, label: str) -> None:
        if tuple((item.name, item.size) for item in stmt.mesh.topologies) != ENGINE_MESH:
            raise ValueError(f"{label}: expected one ANE engine in the mesh")
        super().generic_visit(stmt, label)

    def visit_Evaluate(self, stmt: core.Evaluate, label: str) -> None:
        call = expr.Call(stmt.callable, stmt.args, type=types.TupleType.Void)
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
    positions = [call for call in walker.calls if isinstance(call.target, tir.Binary) and call.target.interleave and call.target.window is None]
    if positions:
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"{label}: the position chain needs one input and one output")
        check_position_windows(ctx, walker.calls, len(positions), label)
    for call in walker.calls:
        ctx.emit_call(call, label)
    moved = [(register, buffer) for transfer in ctx.transfers for register, buffer in transfer.items()]
    if {buffer for register, buffer in moved if register == context.RESULT} != outputs:
        which = "the output" if len(outputs) == 1 else "each output"
        raise ValueError(f"{label}: {which} must be written by T.ane.store or direct convolution")
    if any(buffer not in inputs for register, buffer in moved if register == context.SOURCE):
        raise ValueError(f"{label}: the schedule must read the function's inputs")


def check_position_windows(ctx: context.Context, calls: list[expr.Call], count: int, label: str) -> None:
    """Verify the scheduled producer and its reverse channel windows."""
    first = calls[0]
    if len(calls) != 1 + 3 * count or not isinstance(first.target, tir.Conv) or not first.target.source_dma:
        raise ValueError(f"{label}: position ADD requires one explicit source DMA producer")
    window = window_rules.for_source(tuple(first.args[0].type.shape), count)
    if window is None or (first.target.padding, first.target.padding_right or 0) != ((0, window.left), window.right):
        raise ValueError(f"{label}: position ADD needs verified command words and L2 pitches for its geometry")
    for index, (conv, add, store) in enumerate(zip(calls[1::3], calls[2::3], calls[3::3], strict=True)):
        if (not isinstance(conv.target, tir.Conv) or conv.target.stride != (2, 2)
                or conv.args[0] is not first.args[2] or not isinstance(add.target, tir.Binary)
                or add.target.interleave != window_rules.INTERLEAVE or conv.args[2] is not add.args[0]
                or not isinstance(store.target, tir.Store) or add.args[2] is not store.args[0]
                or ctx.address_of(store.args[1]) != (count - index - 1) * window.group.channels * window.group.channel):
            raise ValueError(f"{label}: position ADD requires reverse output channel windows and constant sources")
    ctx.position_windows = count
    ctx.position_window = window


def build_context(fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None) -> context.Context:
    """Emit the passes and retain their symbolic operands."""
    ctx = context.Context(constants)
    emit(fn, ctx)
    return ctx


def build_program(fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None) -> isa.Program:
    """The task descriptor stream of one lowered H14 entry."""
    ctx = build_context(fn, constants)
    return program.to_program(ctx.passes, spatial_window=ctx.position_window, headers=ctx.task_headers, interleaved=ctx.interleaved_sources,
                              merged_source_masks=ctx.merged_source_masks)


__all__ = ["Walker", "build_context", "build_program", "view_binding"]
