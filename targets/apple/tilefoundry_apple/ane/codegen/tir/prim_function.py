"""Emit one lowered ANE entry: walk its statements into passes, then frame the descriptors."""

from collections.abc import Mapping

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry_apple.ane import isa, target
from tilefoundry_apple.ane.isa import position
from tilefoundry_apple.ane.codegen import context, program
from tilefoundry_apple.ane.ir import tir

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
    calls = walker.calls
    sparse = [call for call in calls if isinstance(call.target, tir.Conv) and call.target.stride != (1, 1)]
    if sparse and any(isinstance(call.target, tir.Binary) for call in calls):
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"{label}: the position chain needs one input and one output")
        calls = fuse_position_windows(ctx, calls, sparse, label)
    elif len(sparse) == 8:
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"{label}: the W641 sparse chain needs one input and one output")
        calls = fuse_sparse_windows(ctx, calls, sparse, label)
    elif sparse:
        if (len(calls) not in (3, 4) or len(sparse) != 1 or not isinstance(calls[0].target, tir.Load)
                or not isinstance(calls[-1].target, tir.Store) or calls[-2] is not sparse[0]
                or not isinstance(calls[1].target, tir.Conv)
                or calls[0].args[1] is not calls[1].args[0]
                or calls[-1].args[0] is not sparse[0].args[2]
                or len(inputs) != 1 or len(outputs) != 1
                or ctx.address_of(calls[0].args[0]) or ctx.address_of(calls[-1].args[1])):
            raise ValueError(f"{label}: sparse stride needs a complete GMEM load, convolution and store")
        ctx.direct_sparse = len(calls) == 3
        ctx.chained_sparse = (
            len(calls) == 4 and calls[1].args[2] is sparse[0].args[0] and not ctx.transfers[1]
        )
        if not (ctx.direct_sparse or ctx.chained_sparse):
            raise ValueError(f"{label}: sparse convolution needs the preceding dense NE result as its only source")
        ctx.transfers[:2] = [ctx.transfers[0] | ctx.transfers[1]]
        calls = calls[1:-1]
    for call in calls:
        ctx.emit_call(call, label)
    moved = [(register, buffer) for transfer in ctx.transfers for register, buffer in transfer.items()]
    if {buffer for register, buffer in moved if register == context.RESULT} != outputs:
        which = "the output" if len(outputs) == 1 else "each output"
        raise ValueError(f"{label}: {which} must be written by T.ane.store")
    if any(buffer not in inputs for register, buffer in moved if register == context.SOURCE):
        raise ValueError(f"{label}: the schedule must read the function's inputs")


def fuse_sparse_windows(ctx: context.Context, calls: list[expr.Call], sparse: list[expr.Call], label: str):
    """Match a dense producer and the verified reverse channel stores."""
    if (len(calls) != 2 + 2 * len(sparse) or not isinstance(calls[0].target, tir.Load)
            or not isinstance(calls[1].target, tir.Conv) or calls[0].args[1] is not calls[1].args[0]
            or ctx.address_of(calls[0].args[0]) or sparse != calls[2::2]):
        raise ValueError(f"{label}: W641 sparse windows need one complete load and dense producer")
    for index, (conv, store) in enumerate(zip(sparse, calls[3::2], strict=True)):
        group = context.tensor_desc_of(store.args[1].type, "stored channels") if isinstance(store.target, tir.Store) else None
        if (conv.target.stride != (2, 2) or conv.args[0] is not calls[1].args[2]
                or group is None or conv.args[2] is not store.args[0]
                or ctx.address_of(store.args[1]) != (len(sparse) - index - 1) * group.channels * group.channel):
            raise ValueError(f"{label}: W641 sparse continuation needs the verified reverse W320 channel windows")
    if ctx.transfers[1] or len(ctx.transfers) != len(sparse) + 2 or any(
        tuple(transfer) != (context.RESULT,) for transfer in ctx.transfers[2:]
    ):
        raise ValueError(f"{label}: each W320 channel window must be directly stored")
    ctx.chained_sparse = True
    del ctx.transfers[1]
    return [calls[1], *sparse]


def fuse_position_windows(ctx: context.Context, calls: list[expr.Call], sparse: list[expr.Call], label: str):
    """Match the verified dense producer and alternating sparse/PE windows."""
    count = len(sparse)
    if (len(calls) != 2 + 3 * count
            or not isinstance(calls[0].target, tir.Load) or not isinstance(calls[1].target, tir.Conv)
            or calls[0].args[1] is not calls[1].args[0] or ctx.address_of(calls[0].args[0])
            or sparse != calls[2::3] or ctx.transfers[1]):
        raise ValueError(f"{label}: sparse position ADD needs the verified two- or eight-window producer")
    source = tuple(calls[0].args[0].type.shape)
    window = position.for_source(source, count)
    if window is None:
        raise ValueError(f"{label}: position ADD needs verified command words and L2 pitches for its geometry")
    producer = calls[1].target
    if (producer.padding != (0, window.left) or (producer.padding_right or 0) != window.right):
        raise ValueError(f"{label}: position ADD padding must match the verified source geometry")
    for index, (conv, add, store) in enumerate(zip(sparse, calls[3::3], calls[4::3], strict=True)):
        if (conv.target.stride != (2, 2) or conv.args[0] is not calls[1].args[2]
                or not isinstance(add.target, tir.Binary) or conv.args[2] is not add.args[0]
                or add.args[1].type.storage is not expr.StorageKind.GMEM
                or not isinstance(store.target, tir.Store) or add.args[2] is not store.args[0]
                or ctx.address_of(store.args[1]) != (count - index - 1) * window.group.channels * window.group.channel):
            raise ValueError(f"{label}: position ADD needs reverse channel windows and a constant rhs")
    ctx.chained_sparse = True
    ctx.position_windows = count
    ctx.position_window = window
    del ctx.transfers[1]
    return [calls[1], *(call for call in calls[2:] if not isinstance(call.target, tir.Store))]


def build_context(fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None) -> context.Context:
    """Emit the passes and retain their symbolic operands."""
    ctx = context.Context(constants)
    emit(fn, ctx)
    return ctx


def build_program(fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None) -> isa.Program:
    """The task descriptor stream of one lowered H14 entry."""
    ctx = build_context(fn, constants)
    return program.to_program(ctx.passes, spatial_window=ctx.position_window)


__all__ = ["Walker", "build_context", "build_program", "view_binding"]
