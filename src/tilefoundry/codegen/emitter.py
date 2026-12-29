"""C++ source emitters shared by target code generators."""

from __future__ import annotations

from collections.abc import Callable

from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core, expr, tir, types, utils

from .context import EmitContext
from .registry import registry
from .scalar_expr import (
    INT64_BOUNDS,
    compare,
    dim_bounds,
    integer_literal,
    render_dim_call,
    signed,
    within_int,
)
from .signature import UnitIdSignature


class CppEmitter(core.StmtExprVisitor[str | None]):
    """Visit C++ statements and expressions of one target."""

    def __init__(self, target: tilefoundry_target.Target) -> None:
        self.target = target

    def context(self, **state) -> EmitContext:
        """Create the context for a new function."""
        return EmitContext(self, **state)

    def write(self, fn: core.PrimFunction, **state) -> EmitContext:
        """Visit *fn* in a new context and return that context with the text in it."""
        ctx = self.context(**state)
        self.visit(fn, ctx)
        return ctx

    def handler(self, op: type[expr.Op]) -> Callable:
        handler = registry.get((type(self.target), op), None)
        if handler is None:
            raise RuntimeError(
                f"no codegen handler for {op.__name__} on {tilefoundry_target.summary(self.target)}"
            )
        return handler

    def generic_visit(self, node, ctx: EmitContext) -> None:
        raise RuntimeError(
            f"no codegen handler for {type(node).__name__} on {tilefoundry_target.summary(self.target)}"
        )

    def visit_Sequential(self, node: core.Sequential, ctx: EmitContext) -> None:
        for stmt in node.body:
            self.visit(stmt, ctx)

    def visit_If(self, node: core.If, ctx: EmitContext) -> None:
        with ctx.cpp_scope(f"if ({ctx.scalar(node.cond)})"):
            self.visit(node.then_body, ctx)
        if getattr(node.else_body, "body", None):
            with ctx.cpp_scope("else"):
                self.visit(node.else_body, ctx)

    def visit_For(self, node: core.For, ctx: EmitContext) -> None:
        name = ctx.name_for(node.induction_var)
        index, stops = index_type(node)
        start, stop, step = (
            signed(bound, ctx.scalar(bound), index)
            for bound in (node.start, node.stop, node.step)
        )
        advance = (
            f"{name} = tilefoundry::next_index({name}, {stop}, {step})"
            if stops
            else f"{name} += {step}"
        )
        with ctx.cpp_scope(f"for ({index} {name} = {start}; {name} < {stop}; {advance})"):
            self.visit(node.body, ctx)

    def visit_While(self, node: core.While, ctx: EmitContext) -> None:
        with ctx.cpp_scope(f"while ({ctx.scalar(node.cond)})"):
            self.visit(node.body, ctx)

    def visit_Return(self, node: core.Return, ctx: EmitContext) -> None:
        ctx.emit("return;")

    def visit_Abort(self, node: tir.abort.Abort, ctx: EmitContext) -> None:
        ctx.emit("__trap();")

    def visit_LetStmt(self, node: core.LetStmt, ctx: EmitContext) -> None:
        ctx.emit_declaration(node.var, ctx.expr(node.value))

    def visit_Evaluate(self, node: core.Evaluate, ctx: EmitContext) -> None:
        key = type(node.callable)
        if isinstance(node.callable, core.FunctionRef):
            raise RuntimeError(f"no codegen handler for Op {key.__name__} on {tilefoundry_target.summary(self.target)}")
        if self.handler(key)(node, ctx) is not None:
            raise RuntimeError(f"{key.__name__} returns expression text and cannot be emitted in Evaluate")

    def visit_Constant(self, node: expr.Constant, ctx: EmitContext) -> str:
        if isinstance(node.type, types.PointerType) or not isinstance(node.value, (bool, int)):
            raise NotImplementedError(
                f"Constant value of type {type(node.value).__name__!r} is not supported (only int / bool)."
            )
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return integer_literal(node.value)

    def visit_Var(self, node: expr.Var, ctx: EmitContext) -> str:
        return ctx.name_for(node)

    def visit_ShapeOf(self, node: core.ShapeOf, ctx: EmitContext) -> str:
        extent = node.param.type.shape[node.axis]
        if isinstance(extent, int):
            return integer_literal(extent)
        return extent_name(node.param, node.axis)

    def visit_Call(self, node: expr.Call, ctx: EmitContext) -> str:
        rendered = render_dim_call(node, ctx.scalar)
        if rendered is None:
            rendered = compare(node, ctx.scalar)
        return self.value(node, type(node.target), ctx) if rendered is None else rendered

    def value(self, node, key: type, ctx: EmitContext) -> str:
        rendered = self.handler(key)(node, ctx)
        if not isinstance(rendered, str):
            raise RuntimeError(f"{key.__name__} must return expression text when emitted as a value")
        return rendered

    def expr_generic_visit(self, node: expr.Expr, ctx: EmitContext) -> str:
        raise NotImplementedError(f"Expr type {type(node).__name__!r} is not supported")


def extent_name(param: expr.Var, axis: int) -> str:
    return f"{param.name}_shape_{axis}"


def dynamic_axes(param: expr.Var) -> tuple[int, ...]:
    ty = param.type
    if isinstance(ty, types.ObjectType):
        return ()
    assert isinstance(ty, types.TensorType), (
        f"param {param.name!r} must be TensorType, got {type(ty).__name__}"
    )
    return tuple(axis for axis, dim in enumerate(ty.shape) if isinstance(dim, expr.DimVar))


def stride_name(param: expr.Var, axis: int) -> str:
    return f"{param.name}_stride_{axis}"


def dynamic_strides(param: expr.Var, unit_ids: tuple[UnitIdSignature, ...]) -> dict[int, expr.DimVar]:
    """The strides that the Tensor of *param* states, by their axis in that Tensor.

    After the axes of its shape, the Tensor has one axis for each mesh axis of *unit_ids*
    that splits the type. Its stride is the distance between two parts.
    """
    strides = utils.split_strides(param.type, tuple(unit_id.topology for unit_id in unit_ids))
    first = len(getattr(param.type, "shape", ()))
    return {axis: stride for axis, stride in enumerate(strides, first) if isinstance(stride, expr.DimVar)}


def index_type(loop: core.For) -> tuple[str, bool]:
    """The C++ type of *loop*'s index, and whether its increment stops at the stop.

    The type holds the start, the stop and the step, and an unsigned one is cast to it.
    The index runs from the least start to one below the greatest stop, and its last
    increment adds the greatest step. It is an `int` when one holds all of these, else an
    `int64_t`, the IR's width.
    An `int64_t` steps through `next_index`, which stops at the stop, when its last
    increment may pass it or its bounds are not known.
    """
    start, stop, step = (dim_bounds(bound) for bound in (loop.start, loop.stop, loop.step))
    if start is None or stop is None or step is None:
        return "int64_t", True
    last = stop[1] - 1 + step[1]
    if within_int((min(start[0], stop[0]), max(start[1], stop[1], step[1], last))):
        return "int", False
    return "int64_t", last > INT64_BOUNDS[1]


__all__ = ["CppEmitter", "dynamic_axes", "dynamic_strides", "extent_name", "stride_name"]
