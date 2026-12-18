"""C++ source emitters shared by target code generators."""

from __future__ import annotations

from tilefoundry import target
from tilefoundry.ir import core, expr, tir, types

from .scalar_expr import INT64_BOUNDS, dim_bounds, render_scalar_expr, signed, within_int


class CppEmitter(core.StmtVisitor[None]):
    """Write C++ from TIR; the context carries state, this class traverses.

    It tells the context which blocks run whenever their head is reached -- a
    ``for`` over constant bounds with at least one round -- and which statements
    can leave the function, for a target that asks what runs on every launch.
    """

    def __init__(self, *, context) -> None:
        self.context = context

    def visit(self, node, ctx=None):
        handler = self.context.stmt_handler(type(node))
        return handler(node, self) if handler is not None else super().visit(node, ctx)

    def emit(self, line: str) -> None:
        self.context.emit(line)

    def indent(self, always: bool = False) -> None:
        self.context.indent(always)

    def dedent(self) -> None:
        self.context.dedent()

    def statement(self, text: str) -> None:
        self.emit(f"{text};")

    def generic_visit(self, node, ctx=None) -> None:
        raise RuntimeError(f"no codegen handler for {type(node).__name__} on {target.summary(self.context.target)}")

    def visit_Sequential(self, node: core.Sequential, ctx=None) -> None:
        for stmt in node.body:
            self.visit(stmt, ctx)

    def visit_If(self, node: core.If, ctx=None) -> None:
        cond = self.render_scalar(node.cond)
        self.emit(f"if ({cond}) {{")
        self.indent()
        self.visit(node.then_body, ctx)
        self.dedent()
        if getattr(node.else_body, "body", None):
            self.emit("} else {")
            self.indent()
            self.visit(node.else_body, ctx)
            self.dedent()
        self.emit("}")

    def visit_For(self, node: core.For, ctx=None) -> None:
        name = self.context.name_for(node.induction_var)
        index, stops = index_type(node)
        start, stop, step = (
            signed(bound, self.render_scalar(bound), index)
            for bound in (node.start, node.stop, node.step)
        )
        advance = (
            f"{name} = tilefoundry::next_index({name}, {stop}, {step})"
            if stops
            else f"{name} += {step}"
        )
        self.emit(f"for ({index} {name} = {start}; {name} < {stop}; {advance}) {{")
        self.indent(always=runs_at_least_once(node))
        self.visit(node.body, ctx)
        self.dedent()
        self.emit("}")

    def visit_While(self, node: core.While, ctx=None) -> None:
        self.emit(f"while ({self.render_scalar(node.cond)}) {{")
        self.indent()
        self.visit(node.body, ctx)
        self.dedent()
        self.emit("}")

    def visit_Return(self, node: core.Return, ctx=None) -> None:
        self.context.leaves()
        self.statement("return")

    def visit_Abort(self, node: tir.abort.Abort, ctx=None) -> None:
        self.statement("__trap()")

    def visit_LetStmt(self, node: core.LetStmt, ctx=None) -> None:
        """Bind a tuple or an op through the target, and a rank-0 unmaterialized value as a scalar.

        A rank-0 variable with storage is a tensor of one element and is read as one, so only
        a rank-0 unmaterialized variable is a scalar. Any other value is a tensor, which only
        the op that writes it names: a C++ copy of one that holds its own storage would be a
        second tensor. A tensor op with no writer here is reported as missing one.
        """
        if isinstance(node.value, expr.Tuple):
            self.context.handler_for(expr.Tuple)(node, self.context)
            return
        scalar = unmaterialized_scalar(node.var.type)
        call = node.value if isinstance(node.value, expr.Call) else None
        written = call is not None and self.context.stmt_handler(type(call.target)) is not None
        if written or (call is not None and not scalar):
            self.emit_let_op(call, node)
            return
        stored = isinstance(node.value, expr.Var) and not unmaterialized_scalar(node.value.type)
        if not scalar or stored:
            raise RuntimeError(
                f"LetStmt {node.var.name}: codegen binds a tensor only through the op that "
                f"writes it, got {type(node.value).__name__}"
            )
        self.emit(f"auto {self.context.name_for(node.var)} = {self.render_scalar(node.value)};")

    def visit_Evaluate(self, node: core.Evaluate, ctx=None) -> None:
        op = node.callable
        if isinstance(op, core.FunctionRef):
            raise RuntimeError(f"no codegen handler for Op {type(op).__name__} on {target.summary(self.context.target)}")
        self.emit_evaluate_op(expr.Call(type=types.TupleType.Void, target=op, args=node.args))

    def emit_evaluate_op(self, call: expr.Call) -> None:
        handler = self.context.handler_for(type(call.target))
        handler(call, self.context)

    def emit_let_op(self, call: expr.Call, stmt: core.LetStmt) -> None:
        handler = self.context.handler_for(type(call.target))
        handler(stmt, self.context)

    def render_scalar(self, node) -> str:
        return render_scalar_expr(node, self.context)


def unmaterialized_scalar(type_) -> bool:
    """Whether *type_* is the rank-0 unmaterialized form, a value with no storage of its own.

    See [types §10](docs/spec/types.md#10-unmaterialized-values).
    """
    return (
        isinstance(type_, types.TensorType)
        and type_.shape == ()
        and type_.storage is expr.StorageKind.UMAT
    )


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


def runs_at_least_once(loop: core.For) -> bool:
    """Whether *loop* has constant bounds and runs at least once."""
    start, stop, step = (constant_int(bound) for bound in (loop.start, loop.stop, loop.step))
    return None not in (start, stop, step) and 0 < step and start < stop


def constant_int(value) -> int | None:
    """*value* as an ``int`` when it is a constant one, else None."""
    if isinstance(value, expr.Constant):
        value = value.value
    return value if isinstance(value, int) and not isinstance(value, bool) else None


__all__ = ["CppEmitter"]
