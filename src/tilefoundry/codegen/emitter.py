"""C++ source emitters shared by target code generators."""

from __future__ import annotations

from collections.abc import Callable

from tilefoundry import target as tilefoundry_target
from tilefoundry.ir import core, expr, tir, types

from .context_builder import Context, EmissionGroup
from .linkable_module import LinkableModule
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


class CppEmitter(core.StmtExprVisitor[str | None]):
    """Write C++ statements and return C++ expression text."""

    def __init__(
        self,
        target: tilefoundry_target.Target,
        program: Context | None = None,
        group: EmissionGroup | None = None,
    ) -> None:
        self.target = target
        self.program = program
        self.group = group
        self.lines: list[str] = []
        self.depth = 0
        self.var_names: dict[int, str] = {}
        self.bindings: dict[int, tuple[expr.Var, expr.Expr | core.Allocate]] = {}
        self.counter = 0
        self.kernel_param_ids: set[int] = set()

    @classmethod
    def create(cls, target, program: Context, group: EmissionGroup) -> CppEmitter:
        if cls is CppEmitter:
            raise tilefoundry_target.UnsupportedCapabilityError(
                f"{tilefoundry_target.summary(target)}: no code generator"
            )
        return cls(target, program, group)

    def finish(self) -> LinkableModule:
        """Assemble the source written for this group."""
        raise NotImplementedError

    def handler(self, op: type[expr.Op]) -> Callable:
        handler = registry.get((type(self.target), op), None)
        if handler is None:
            raise RuntimeError(
                f"no codegen handler for {op.__name__} on {tilefoundry_target.summary(self.target)}"
            )
        return handler

    def generic_visit(self, node, ctx=None) -> None:
        raise RuntimeError(
            f"no codegen handler for {type(node).__name__} on {tilefoundry_target.summary(self.target)}"
        )

    def register_kernel_param(self, var) -> None:
        """Bind a declared parameter to its own name, which no counter suffixes."""
        key = id(var)
        self.var_names[key] = var.name
        self.kernel_param_ids.add(key)

    def is_kernel_param(self, var) -> bool:
        return id(var) in self.kernel_param_ids

    def emit(self, line: str) -> None:
        self.lines.append("  " * self.depth + line)

    def blank(self) -> None:
        self.lines.append("")

    def indent(self) -> None:
        self.depth += 1

    def dedent(self) -> None:
        self.depth -= 1

    def reset_function(self) -> None:
        """Discard function-local state while keeping the name counter."""
        self.var_names.clear()
        self.bindings.clear()
        self.kernel_param_ids.clear()

    def bind(self, var: expr.Var, value: expr.Expr | core.Allocate) -> None:
        """Record a let value or storage declaration by binding identity."""
        self.bindings[id(var)] = (var, value)

    def bound(self, var: expr.Var) -> expr.Expr | core.Allocate | None:
        """The value or storage declaration that binds *var*, if recorded."""
        binding = self.bindings.get(id(var))
        return None if binding is None else binding[1]

    def next_id(self) -> int:
        """The next number of the counter that suffixes every invented name."""
        self.counter += 1
        return self.counter

    def name_for(self, var) -> str:
        """The C++ name of *var*, invented once and kept within the current function."""
        key = id(var)
        if key in self.var_names:
            return self.var_names[key]
        name = f"{var.name}_{self.next_id()}"
        self.var_names[key] = name
        return name

    def source(self) -> str:
        return "\n".join(self.lines) + "\n"

    def capture(self, fn) -> str:
        """Run ``fn(ctx)`` against a fresh line buffer and return what it wrote.

        Indentation and names carry across the swap; only the buffer is
        isolated, which is how a sub-sequence becomes a string a template can
        splice in.
        """
        saved_lines = self.lines
        self.lines = []
        try:
            fn(self)
            return "\n".join(self.lines)
        finally:
            self.lines = saved_lines

    def expr(self, node: expr.Expr) -> str:
        return self.visit_expr(node)

    def visit_Sequential(self, node: core.Sequential, ctx=None) -> None:
        for stmt in node.body:
            self.visit(stmt, ctx)

    def visit_If(self, node: core.If, ctx=None) -> None:
        cond = self.scalar(node.cond)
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
        name = self.name_for(node.induction_var)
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
        self.emit(f"for ({index} {name} = {start}; {name} < {stop}; {advance}) {{")
        self.indent()
        self.visit(node.body, ctx)
        self.dedent()
        self.emit("}")

    def visit_While(self, node: core.While, ctx=None) -> None:
        self.emit(f"while ({self.scalar(node.cond)}) {{")
        self.indent()
        self.visit(node.body, ctx)
        self.dedent()
        self.emit("}")

    def visit_Return(self, node: core.Return, ctx=None) -> None:
        self.emit("return;")

    def visit_Abort(self, node: tir.abort.Abort, ctx=None) -> None:
        self.emit("__trap();")

    def visit_LetStmt(self, node: core.LetStmt, ctx=None) -> None:
        value = self.visit_expr(node.value)
        self.emit(f"auto {self.name_for(node.var)} = {value};")
        self.bind(node.var, node.value)

    def visit_Evaluate(self, node: core.Evaluate, ctx=None) -> None:
        key = type(node.callable)
        if isinstance(node.callable, core.FunctionRef):
            raise RuntimeError(f"no codegen handler for Op {key.__name__} on {tilefoundry_target.summary(self.target)}")
        if self.handler(key)(node, self) is not None:
            raise RuntimeError(f"{key.__name__} returns expression text and cannot be emitted in Evaluate")

    def visit_Constant(self, node: expr.Constant, ctx=None) -> str:
        if isinstance(node.type, types.PointerType) or not isinstance(node.value, (bool, int)):
            raise NotImplementedError(
                f"Constant value of type {type(node.value).__name__!r} is not supported (only int / bool)."
            )
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return integer_literal(node.value)

    def visit_Var(self, node: expr.Var, ctx=None) -> str:
        return self.name_for(node)

    def visit_ShapeOf(self, node: core.ShapeOf, ctx=None) -> str:
        extent = node.param.type.shape[node.axis]
        if isinstance(extent, int):
            return integer_literal(extent)
        return extent_name(node.param, node.axis)

    def visit_Call(self, node: expr.Call, ctx=None) -> str:
        rendered = render_dim_call(node, self.scalar)
        if rendered is None:
            rendered = compare(node, self.scalar)
        return self.value(node, type(node.target)) if rendered is None else rendered

    def value(self, node, key: type) -> str:
        rendered = self.handler(key)(node, self)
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


def extent_name(param: expr.Var, axis: int) -> str:
    return f"{param.name}_shape_{axis}"


def dynamic_axes(param: expr.Var) -> tuple[int, ...]:
    ty = param.type
    assert isinstance(ty, types.TensorType), (
        f"param {param.name!r} must be TensorType, got {type(ty).__name__}"
    )
    return tuple(axis for axis, dim in enumerate(ty.shape) if isinstance(dim, expr.DimVar))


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


__all__ = ["CppEmitter", "dynamic_axes", "extent_name"]
