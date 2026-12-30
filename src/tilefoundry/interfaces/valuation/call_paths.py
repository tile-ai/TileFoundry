"""Enumerate the functions a Module tree declares and their effective execution contexts."""

from tilefoundry.ir import core, expr

from .context import Context

__all__ = ["collect_functions", "reached_contexts"]


def collect_functions(root) -> dict[core.FunctionRef, Context]:
    """Every function declared in the Module tree, once, keyed by its root-relative reference."""
    found, modules, functions = {}, set(), set()

    def visit(node, path, target, topologies):
        if id(node) in modules:
            return
        modules.add(id(node))
        target = node.target if node.target is not None else target
        topologies = node.topologies if node.topologies is not None else topologies
        for function in node.functions:
            if id(function) not in functions:
                functions.add(id(function))
                found[core.FunctionRef(path, function.name)] = Context(node, function, target, topologies)
        for key, slot in node.children.items():
            for index, child in enumerate(core.instances(slot)):
                visit(child, (*path, key, index) if isinstance(slot, tuple) else (*path, key), target, topologies)

    visit(root, (), root.target, root.effective_topologies())
    return found


def reached_contexts(ctx):
    """Every context the function of *ctx* reaches by calls and launches, at any depth, once each.

    Each reference resolves from the context of the function that states it; a
    reference that does not resolve raises.
    """
    visited, pending = set(), [ctx]
    while pending:
        current = pending.pop()
        for ref in function_references(current.function):
            inner = current.enter_reference(ref)
            if (id(inner.function), id(inner.module)) not in visited:
                visited.add((id(inner.function), id(inner.module)))
                pending.append(inner)
                yield inner


def function_references(function):
    """Every reference the bodies of *function* and of its variants name.

    An HIR body names a callee as a Call target; a TIR body as an Evaluate
    callable, or as an operand of an invocation.
    """
    for body in (function.body, *(variant.body for variant in function.variants)):
        if body is None:
            continue
        if isinstance(function, core.PrimFunction):
            found = References()
            found.visit(body)
            yield from found.refs
            continue
        for node in core.collect_exprs(body):
            if isinstance(node, expr.Call) and isinstance(node.target, core.FunctionRef):
                yield node.target


class References(core.StmtVisitor[None]):
    """Collect the references of each TIR invocation."""

    def __init__(self):
        self.refs = []

    def generic_visit(self, stmt, ctx=None):
        """Enter control flow only; a custom leaf, such as an intrinsic, names no callee."""
        if isinstance(stmt, (core.Sequential, core.For, core.While, core.If, core.MeshScope)):
            super().generic_visit(stmt, ctx)

    def visit_Evaluate(self, stmt, ctx=None):
        if isinstance(stmt.callable, core.FunctionRef):
            self.refs.append(stmt.callable)
        self.refs.extend(arg for arg in stmt.args if isinstance(arg, core.FunctionRef))
