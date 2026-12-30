"""``tir.Launch`` — host-side device-kernel launch effect Op.

``LaunchAttrs`` carries target-owned selector/value pairs consumed by
``Launch``. Target lowering interprets these attributes; launch geometry
is emitted into the generated host entry and is not carried past codegen.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import core, expr, types
from tilefoundry.target import cpu


@dataclass(unsafe_hash=True)
class LaunchAttrs:
    """Authored launch attribute selector/value pairs.

    Target lowering interprets ``entries``; unsupported values are
    rejected there.
    """

    entries: tuple[tuple[Enum, object], ...] = ()


class Launch(expr.Op):
    """Host launch of a device kernel — an effect Op producing no value."""

    cluster = expr.ParamDef(kind="attribute", default=None)
    dynamic_smem = expr.ParamDef(kind="attribute", default=0)
    stream = expr.ParamDef(kind="attribute", default=None)
    attrs = expr.ParamDef(kind="attribute", default=LaunchAttrs())


@typeinfer.register(Launch)
def _(stmt, ctx) -> types.TupleType:
    """Check the CPU launch ABI and the signature of a resolved device callee."""
    if not isinstance(ctx.function.target, cpu.Target):
        ctx.error(stmt, f"Launch in {ctx.function.name!r}: a launch must be in a CPU function")
    if not stmt.args or not isinstance(stmt.args[0], core.FunctionRef):
        ctx.error(stmt, "Launch: args[0] must be a FunctionRef callee")
    ref = stmt.args[0]
    label = f"Launch of {ref.qualified_name!r}"
    if None in ref.path:
        ctx.error(stmt, f"{label}: a launch index must be a constant")
    if len(stmt.args) < 7:
        ctx.error(stmt, f"{label}: expected at least 7 args (callee + six grid/block extents), got {len(stmt.args)}")
    for extent in stmt.args[1:7]:
        type_ = ctx.type_of(extent)
        if not (isinstance(type_, types.TensorType) and not type_.shape and type_.dtype in (expr.DType.i32, expr.DType.i64)):
            ctx.error(stmt, f"{label}: grid/block extent must be a rank-0 integer, got {type_}")
    forwarded = stmt.args[7:]
    for index, arg in enumerate(forwarded):
        type_ = ctx.type_of(arg)
        if isinstance(type_, types.ObjectType):
            continue
        if not isinstance(type_, types.TensorType):
            ctx.error(stmt, f"{label}: forwarded arg[{index}] must be a tensor or object")
        if type_.storage not in (expr.StorageKind.GMEM, expr.StorageKind.HOST):
            ctx.error(stmt, f"{label}: forwarded arg[{index}] must be in global or host memory, got {type_.storage!r}")
    if ctx.module is None:
        return types.TupleType.Void
    try:
        callee = ctx.enter_reference(ref).function
    except ValueError as error:
        ctx.error(stmt, str(error))
    if isinstance(callee, core.PrimFunction):
        if isinstance(callee.target, cpu.Target):
            ctx.error(stmt, f"Launch callee {callee.name!r} must target a device, not the CPU")
        typeinfer.match_signature(stmt, forwarded, callee.params, label, ctx, kind="forwarded arg")
    return types.TupleType.Void


class LaunchExtentMutator(core.ExprCloner):
    """Rewrite a launch extent so each bare ``DimVar`` reads a forwarded tensor axis.

    A ``ShapeOf`` already names its tensor and axis, as the TIR printer writes it, and is kept.
    """

    def __init__(self, dimvar_src) -> None:
        super().__init__()
        self.dimvar_src = dimvar_src

    def visit_DimVar(self, dim, ctx=None):
        src = self.dimvar_src.get(id(dim))
        if src is None:
            raise ValueError(
                f"launch_call: launch extent references dimension variable "
                f"{dim.name!r}, which is not a bare axis of any forwarded "
                f"tensor argument; its runtime extent cannot be resolved"
            )
        arg, axis = src
        return core.ShapeOf(param=arg, axis=axis)


def launch_call(
    callee,
    forwarded_args,
    grid,
    block,
    *,
    ref=None,
    cluster=None,
    dynamic_smem=0,
    stream=None,
    attrs=None,
):
    """Build a host ``Evaluate(Launch(...), args)`` for *callee*.

    Launch extents canonicalize to scalar expressions. Bare ``DimVar`` values
    become ``ShapeOf`` calls only when exactly one forwarded tensor axis
    provides their identity; missing or ambiguous runtime sources are rejected.
    A ``ShapeOf`` is kept as written.

    See [tir §2.3](docs/spec/tir.md#23-tir-ops).
    """
    forwarded_args = tuple(forwarded_args)
    i64 = types.TensorType.from_scalar(expr.DType.i64, storage=expr.StorageKind.RMEM)

    dimvar_src: dict[int, tuple] = {}
    for param, arg in zip(callee.params, forwarded_args):
        pty = getattr(param, "type", None)
        if not isinstance(pty, types.TensorType):
            continue
        for axis, dim in enumerate(pty.shape):
            if not isinstance(dim, expr.DimVar):
                continue
            src = (arg, axis)
            prev = dimvar_src.get(id(dim))
            if prev is not None and prev != src:
                raise ValueError(
                    f"launch_call: dimension variable {dim.name!r} is bound to "
                    f"more than one forwarded tensor source; a host launch "
                    f"extent cannot choose one without a runtime shape check"
                )
            dimvar_src.setdefault(id(dim), src)

    mutator = LaunchExtentMutator(dimvar_src)

    def canon(dim):
        if type(dim) is int:
            return expr.Constant(type=i64, value=dim)
        if isinstance(dim, (expr.Expr, expr.DimVar)):
            return mutator.visit(dim)
        return dim

    grid_e = tuple(canon(d) for d in grid)
    block_e = tuple(canon(d) for d in block)

    ref = core.FunctionRef((), callee.name) if ref is None else ref
    op = Launch(
        cluster=cluster,
        dynamic_smem=dynamic_smem,
        stream=stream,
        attrs=attrs if attrs is not None else LaunchAttrs(),
    )
    return core.Evaluate(callable=op, args=(ref, *grid_e, *block_e, *forwarded_args))


def launches(function) -> tuple[core.Evaluate, ...]:
    """The Launch statements a host entry issues, in order; empty for any other function."""
    if not isinstance(function, core.PrimFunction):
        return ()
    return tuple(
        stmt for stmt in function.body.body
        if isinstance(stmt, core.Evaluate) and isinstance(stmt.callable, Launch)
    )


__all__ = [
    "Launch",
    "launches",
    "launch_call",
    "LaunchAttrs",
]
