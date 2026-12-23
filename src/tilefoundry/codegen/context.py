"""Function-local state for writing C++ source."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Protocol, Self

from tilefoundry.ir import core, expr, types

from .signature import UnitIdSignature


class ExpressionVisitor(Protocol):
    def visit_expr(self, node: expr.Expr, ctx: EmitContext) -> str | None: ...


@dataclass
class EmitContext:
    """Write one function's C++ text.

    ``symbol`` is the root of its C++ names, ``module`` the Module that holds it, and
    ``unit_ids`` the ids a call has to carry.
    """

    emitter: ExpressionVisitor
    symbol: str = ""
    module: core.Module | None = None
    unit_ids: tuple[UnitIdSignature, ...] = ()
    lines: list[str] = field(default_factory=list)
    depth: int = 0
    var_names: dict[int, str] = field(default_factory=dict)
    bindings: dict[int, tuple[expr.Var, expr.Expr | core.Allocate]] = field(default_factory=dict)
    name_ids: Iterator[int] = field(default_factory=lambda: count(1))
    kernel_param_ids: set[int] = field(default_factory=set)
    memo: dict[int, tuple[expr.Expr, str]] = field(default_factory=dict)

    def frame(self) -> Self:
        """Share the function's output and bindings, with a fresh expression memo."""
        return replace(self, memo={})

    def register_kernel_param(self, var: expr.Var) -> None:
        """Bind a declared parameter to its own name, without a generated suffix."""
        key = id(var)
        self.var_names[key] = var.name
        self.kernel_param_ids.add(key)

    def is_kernel_param(self, var: expr.Var) -> bool:
        return id(var) in self.kernel_param_ids

    def emit(self, line: str) -> None:
        self.lines.append("  " * self.depth + line)

    def blank(self) -> None:
        self.lines.append("")

    def indent(self) -> None:
        self.depth += 1

    def dedent(self) -> None:
        self.depth -= 1

    def bind(self, var: expr.Var, value: expr.Expr | core.Allocate) -> None:
        """Record a let value or storage declaration by binding identity."""
        self.bindings[id(var)] = (var, value)

    def bound(self, var: expr.Var) -> expr.Expr | core.Allocate | None:
        """The value or storage declaration that binds *var*, if recorded."""
        binding = self.bindings.get(id(var))
        return None if binding is None else binding[1]

    def next_id(self) -> int:
        """The next number of the counter that suffixes every invented name."""
        return next(self.name_ids)

    def name_for(self, var: expr.Var) -> str:
        """The C++ name of *var*, invented once and kept within the current function."""
        key = id(var)
        if key in self.var_names:
            return self.var_names[key]
        name = f"{var.name}_{self.next_id()}"
        self.var_names[key] = name
        return name

    def source(self) -> str:
        return "\n".join(self.lines) + "\n"

    def expr(self, node: expr.Expr) -> str:
        key = id(node)
        cached = self.memo.get(key)
        if cached is not None:
            return cached[1]
        rendered = self.emitter.visit_expr(node, self)
        assert rendered is not None
        self.memo[key] = (node, rendered)
        return rendered

    def scalar(self, node: expr.Expr) -> str:
        if isinstance(node, expr.Var) and isinstance(node.type, types.TensorType):
            shape = node.type.shape
            if shape == (1,) or (shape == () and node.type.storage is not expr.StorageKind.UMAT):
                return f"{self.expr(node)}(0)"
            if shape != ():
                raise NotImplementedError(
                    f"scalar read from a rank-{len(shape)} tensor of shape {shape} is not supported"
                )
        return self.expr(node)


__all__ = ["EmitContext"]
