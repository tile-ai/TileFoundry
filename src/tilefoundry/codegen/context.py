"""Function-local state for writing C++ source."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import count
from typing import Protocol

from tilefoundry.ir import core, expr, types

from .signature import UnitIdSignature


class ExpressionVisitor(Protocol):
    def visit_expr(self, node: expr.Expr, ctx: EmitContext) -> str | None: ...


@dataclass
class EmitContext:
    """Write one function's C++ text.

    ``symbol`` is the root of its C++ names, ``module`` the Module that holds it, and
    ``unit_ids`` and ``strides`` the ids and the distances a call has to carry.
    """

    emitter: ExpressionVisitor
    symbol: str = ""
    module: core.Module | None = None
    unit_ids: tuple[UnitIdSignature, ...] = ()
    strides: tuple[str, ...] = ()
    lines: list[str] = field(default_factory=list)
    depth: int = 0
    names: dict[int, str] = field(default_factory=dict)
    name_ids: Iterator[int] = field(default_factory=lambda: count(1))

    def emit(self, line: str) -> None:
        self.lines.append("  " * self.depth + line)

    @contextmanager
    def cpp_scope(self, header: str = "") -> Iterator[None]:
        """Enclose the caller's lines in braces, joining ``else`` to the preceding brace."""
        if header == "else" or header.startswith("else "):
            header = f"{self.lines.pop().lstrip()} {header}"
        self.emit(f"{header} {{".lstrip())
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            self.emit("}")

    def emit_declaration(self, var: expr.Var, text: str) -> None:
        """Declare *var* with initializer *text*."""
        self.emit(f"auto {self.name_for(var)} = {text};")

    def emit_call(self, callee: str, *operands: expr.Expr | str) -> None:
        """Write a call statement with IR operands or C++ operand text."""
        written = (operand if isinstance(operand, str) else self.expr(operand) for operand in operands)
        self.emit(f"{callee}({', '.join(written)});")

    def next_id(self) -> int:
        """The next number of the counter that suffixes every invented name."""
        return next(self.name_ids)

    def name_for(self, var: expr.Var) -> str:
        """The C++ name of *var*, invented once and kept within the function."""
        if id(var) not in self.names:
            self.names[id(var)] = f"{var.name}_{self.next_id()}"
        return self.names[id(var)]

    def source(self) -> str:
        return "\n".join(self.lines) + "\n"

    def expr(self, node: expr.Expr) -> str:
        rendered = self.emitter.visit_expr(node, self)
        assert rendered is not None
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
