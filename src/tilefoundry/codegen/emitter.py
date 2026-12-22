"""C++ source emitters shared by target code generators."""

from __future__ import annotations

from tilefoundry import target
from tilefoundry.ir import core, expr, tir, types

from .scalar_expr import (
    INT64_BOUNDS,
    compare,
    dim_bounds,
    integer_literal,
    render_dim_call,
    signed,
    within_int,
)
from .signature import tensor_signature_of


class CppEmitter(core.StmtExprVisitor[str | None]):
    """Write C++ statements and return C++ expression text."""

    def __init__(self, *, context) -> None:
        self.context = context

    def visit(self, node, ctx=None):
        handler = self.context.stmt_handler(type(node))
        return handler(node, self.context) if handler is not None else super().visit(node, ctx)

    def generic_visit(self, node, ctx=None) -> None:
        raise RuntimeError(f"no codegen handler for {type(node).__name__} on {target.summary(self.context.target)}")

    def visit_Sequential(self, node: core.Sequential, ctx=None) -> None:
        for stmt in node.body:
            self.visit(stmt, ctx)

    def visit_If(self, node: core.If, ctx=None) -> None:
        cond = self.scalar(node.cond)
        self.context.emit(f"if ({cond}) {{")
        self.context.indent()
        self.visit(node.then_body, ctx)
        self.context.dedent()
        if getattr(node.else_body, "body", None):
            self.context.emit("} else {")
            self.context.indent()
            self.visit(node.else_body, ctx)
            self.context.dedent()
        self.context.emit("}")

    def visit_For(self, node: core.For, ctx=None) -> None:
        name = self.context.name_for(node.induction_var)
        index, stops = index_type(node)
        start, stop, step = (
            signed(bound, self.scalar(bound), index)
            for bound in (node.start, node.stop, node.step)
        )
        advance = (
            f"{name} = tilefoundry::next_index({name}, {stop}, {step})"
            if stops
            else f"{name} += {step}"
        )
        self.context.emit(f"for ({index} {name} = {start}; {name} < {stop}; {advance}) {{")
        self.context.indent()
        self.visit(node.body, ctx)
        self.context.dedent()
        self.context.emit("}")

    def visit_While(self, node: core.While, ctx=None) -> None:
        self.context.emit(f"while ({self.scalar(node.cond)}) {{")
        self.context.indent()
        self.visit(node.body, ctx)
        self.context.dedent()
        self.context.emit("}")

    def visit_Return(self, node: core.Return, ctx=None) -> None:
        self.context.emit("return;")

    def visit_Abort(self, node: tir.abort.Abort, ctx=None) -> None:
        self.context.emit("__trap();")

    def visit_LetStmt(self, node: core.LetStmt, ctx=None) -> None:
        value = self.visit_expr(node.value)
        self.context.emit(f"auto {self.context.name_for(node.var)} = {value};")
        self.context.bind(node.var, node.value)

    def visit_Evaluate(self, node: core.Evaluate, ctx=None) -> None:
        key = type(node.callable)
        if isinstance(node.callable, core.FunctionRef):
            raise RuntimeError(f"no codegen handler for Op {key.__name__} on {target.summary(self.context.target)}")
        if self.context.handler_for(key)(node, self.context) is not None:
            raise RuntimeError(f"{key.__name__} returns expression text and cannot be emitted in Evaluate")

    def visit_Constant(self, node: expr.Constant, ctx=None) -> str:
        if isinstance(node.type, types.PointerType) or not isinstance(node.value, (bool, int)):
            return self.context.constant(node)
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return integer_literal(node.value)

    def visit_Var(self, node: expr.Var, ctx=None) -> str:
        return self.context.reference(node)

    def visit_ShapeOf(self, node: core.ShapeOf, ctx=None) -> str:
        extent = node.param.type.shape[node.axis]
        if isinstance(extent, int):
            return integer_literal(extent)
        return self.context.local_extent(tensor_signature_of(node.param), node.axis)

    def visit_Tuple(self, node: expr.Tuple, ctx=None) -> str:
        return self.value(node, expr.Tuple)

    def visit_Call(self, node: expr.Call, ctx=None) -> str:
        rendered = render_dim_call(node, self.scalar)
        if rendered is None:
            rendered = compare(node, self.scalar)
        return self.value(node, type(node.target)) if rendered is None else rendered

    def value(self, node, key: type) -> str:
        rendered = self.context.handler_for(key)(node, self.context)
        if not isinstance(rendered, str):
            raise RuntimeError(f"{key.__name__} must return expression text when emitted as a value")
        return rendered

    def expr_generic_visit(self, node: expr.Expr, ctx=None) -> str:
        raise NotImplementedError(f"Expr type {type(node).__name__!r} is not supported")

    def scalar(self, node: expr.Expr) -> str:
        if isinstance(node, expr.Var) and isinstance(node.type, types.TensorType):
            shape = node.type.shape
            if shape == (1,) or (shape == () and node.type.storage is not expr.StorageKind.UMAT):
                return f"{self.visit_expr(node)}(0)"
            if shape != ():
                raise NotImplementedError(
                    f"scalar read from a rank-{len(shape)} tensor of shape {shape} is not supported"
                )
        return self.visit_expr(node)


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


__all__ = ["CppEmitter"]
