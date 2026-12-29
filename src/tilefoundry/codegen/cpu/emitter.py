"""Write the CPU host entries of a program."""

from tilefoundry.codegen import emitter
from tilefoundry.ir import core

from .context import Context


class HostEmitter(emitter.CppEmitter):
    """Write the statements of a CPU host entry."""

    def context(self, **state) -> Context:
        return Context(self, **state)

    def visit_PrimFunction(self, node: core.PrimFunction, ctx: Context) -> None:
        if node.source_file is not None:
            raise NotImplementedError(f"entry {node.name!r}: a CPU function cannot have a source_file")
        if not isinstance(node.body, core.Sequential) or not node.body.body:
            raise ValueError(f"entry {node.name!r} body must contain statements")
        for stmt in node.body.body:
            if not isinstance(stmt, (core.Evaluate, core.LetStmt)):
                raise ValueError(f"host entry: expected Evaluate, got {type(stmt).__name__}")
        self.visit(node.body, ctx)

    def visit_ShapeOf(self, node: core.ShapeOf, ctx: Context) -> str:
        return f"{node.param.name}.shape()[{node.axis}]"


__all__ = ["HostEmitter"]
