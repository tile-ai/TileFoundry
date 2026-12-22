"""Effect-form TIR Ops for the CUDA shared-memory barrier object (mbarrier).

[tir](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/tir.md#barrier-object-ops-tirsyncmbarrier_).
"""

from __future__ import annotations

from tilefoundry.interfaces import access, typeinfer, verify
from tilefoundry.ir import expr, pattern, types, utils

__all__ = [
    "MBARRIER_BYTES",
    "MBarrierInit",
    "MBarrierArriveExpectTx",
    "MBarrierWaitParity",
    "MBarrierInvalidate",
    "mbarrier_words",
    "verify_word",
]

MBARRIER_DTYPE = expr.DType.i64
MBARRIER_BYTES = MBARRIER_DTYPE.bit_width // 8


def mbarrier_words(count: int) -> types.TensorType:
    """The shared memory type of *count* mbarrier objects, one 64-bit word each."""
    return types.TensorType((count,), MBARRIER_DTYPE, types.Layout((count,)), expr.StorageKind.SMEM)


@expr.register_op(dialect="T", category="sync", name="mbarrier_init")
class MBarrierInit(expr.Op):
    """Arm ``barrier`` so ``arrive_count`` arrivals complete a phase."""

    execution_mesh = pattern.thread_execution_mesh()

    barrier = expr.ParamDef(
        kind="input", effect=expr.MemoryEffect.WRITE, pattern=pattern.tensor_in(expr.StorageKind.SMEM)
    )
    arrive_count = expr.ParamDef(
        kind="attribute",
        annotation=int,
        pattern=pattern.Wildcard("arrive_count", predicates=(pattern.Wildcard("arrive_count") > 0,)),
    )


@typeinfer.register(MBarrierInit)
def _(call: "Call", ctx: "TypeInferContext") -> types.TupleType:
    return types.TupleType.Void


@expr.register_op(dialect="T", category="sync", name="mbarrier_arrive_expect_tx")
class MBarrierArriveExpectTx(expr.Op):
    """Arrive on ``barrier`` and declare ``tx_bytes`` of asynchronous data."""

    capability = expr.OpCapability("mbarrier.expect_tx")
    execution_mesh = pattern.thread_execution_mesh()

    barrier = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.READ | expr.MemoryEffect.WRITE,
        pattern=pattern.tensor_in(expr.StorageKind.SMEM),
    )
    tx_bytes = expr.ParamDef(
        kind="attribute",
        annotation=int,
        pattern=pattern.Wildcard("tx_bytes", predicates=(pattern.Wildcard("tx_bytes") > 0,)),
    )


@typeinfer.register(MBarrierArriveExpectTx)
def _(call: "Call", ctx: "TypeInferContext") -> types.TupleType:
    return types.TupleType.Void


@expr.register_op(dialect="T", category="sync", name="mbarrier_wait_parity")
class MBarrierWaitParity(expr.Op):
    """Block until ``barrier``'s phase parity reaches ``phase``."""

    capability = expr.OpCapability("mbarrier.try_wait")
    execution_mesh = pattern.thread_execution_mesh()

    barrier = expr.ParamDef(
        kind="input", effect=expr.MemoryEffect.READ, pattern=pattern.tensor_in(expr.StorageKind.SMEM)
    )
    phase = expr.ParamDef(kind="input", effect=expr.MemoryEffect.READ, pattern=pattern.is_scalar_tensor())


@typeinfer.register(MBarrierWaitParity)
def _(call: "Call", ctx: "TypeInferContext") -> types.TupleType:
    return types.TupleType.Void


@verify.register(MBarrierWaitParity)
def verify_parity(call, ctx) -> None:
    """Admit the constant 0 or 1, or a bool: PTX defines no other parity.

    A value computed at run time reaches the check only by its type, so an
    integer one is refused rather than trusted to stay 0 or 1.
    """
    verify_word(call, ctx)
    phase = call.args[1]
    if isinstance(phase, expr.Constant):
        if not (isinstance(phase.value, int) and phase.value in (0, 1)):
            ctx.error(call, f"MBarrierWaitParity phase is 0 or 1, got {phase.value}")
    elif ctx.type_of(phase).dtype != expr.DType.bool:
        ctx.error(
            call,
            "MBarrierWaitParity phase computed at run time must be a bool, "
            "such as a comparison k == 1, so it can only be 0 or 1",
        )


@expr.register_op(dialect="T", category="sync", name="mbarrier_invalidate")
class MBarrierInvalidate(expr.Op):
    """Release ``barrier``'s shared-memory word for other use."""

    execution_mesh = pattern.thread_execution_mesh()

    barrier = expr.ParamDef(
        kind="input", effect=expr.MemoryEffect.WRITE, pattern=pattern.tensor_in(expr.StorageKind.SMEM)
    )


@typeinfer.register(MBarrierInvalidate)
def _(call: "Call", ctx: "TypeInferContext") -> types.TupleType:
    return types.TupleType.Void


@verify.register(MBarrierInit)
@verify.register(MBarrierArriveExpectTx)
@verify.register(MBarrierInvalidate)
def verify_word(call, ctx, index=0) -> None:
    """Require the physical layout of the barrier to share one word across the mesh."""
    layout = ctx.type_of(call.args[index]).layout
    if not isinstance(layout, types.ShardLayout):
        return
    physical = utils.physical_layout(layout)
    if isinstance(physical, types.ShardLayout) and any(
        not isinstance(attr, types.Broadcast) for attr in physical.attrs
    ):
        where = f" in {ctx.function.name!r}" if ctx.function is not None else ""
        ctx.error(call, f"barrier{where}: an mbarrier is one word every unit of the mesh shares")


def barrier_access(call, ctx):
    inputs = [access.state(ctx.type_of(call.args[0]))]
    if len(call.args) > 1:
        inputs.append(access.identity(0))
    return access.iterating((), (*inputs, access.identity(0)))


access.register_relation(MBarrierInit)(barrier_access)
access.register_relation(MBarrierArriveExpectTx)(barrier_access)
access.register_relation(MBarrierWaitParity)(barrier_access)
access.register_relation(MBarrierInvalidate)(barrier_access)
