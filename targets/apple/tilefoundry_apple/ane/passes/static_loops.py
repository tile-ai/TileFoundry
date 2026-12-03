"""Expand constant HIR loops before allocating the H14 descriptor stream."""

from dataclasses import replace
from operator import add, floordiv, mod, mul, sub
from types import MappingProxyType

from tilefoundry import analysis
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, dim, expr
from tilefoundry.ir.hir import math, tensor
from tilefoundry.passes import transforms

INDEX_OPS = MappingProxyType({
    expr.BinaryKind.ADD: add, expr.BinaryKind.SUB: sub, expr.BinaryKind.MUL: mul,
    expr.BinaryKind.FLOOR_DIV: floordiv, expr.BinaryKind.MOD: mod,
})


class Unroll(core.BindingSubstitutionCloner):
    def __init__(self, budget):
        super().__init__()
        self.budget = budget

    def visit_LoopRegion(self, loop, bindings):
        """Use the complete carried tuple as a dependency between consecutive iterations."""
        def bound(value):
            if isinstance(value, expr.Expr):
                value = self.visit(value, bindings)
            return expr.static_dim_value(value)

        start, stop, step = map(bound, (loop.start, loop.extent, loop.step))
        if None in (start, stop, step) or step <= 0:
            raise transforms.LoweringError("ANE loops require constant bounds and a positive step")
        count = len(loop.yield_values)
        carried = tuple(self.visit(arg, bindings) for arg in loop.args[:count])
        captures = {id(p): self.visit(arg, bindings) for p, arg in loop.captures()}
        for index in range(start, stop, step):
            self.budget[0] -= 1
            if self.budget[0] < 0:
                raise transforms.LoweringError("ANE static loop expansion exceeds the analysis node budget")
            local = dict(captures)
            local.update((id(p), value) for p, value in zip(loop.params[:count], carried, strict=True))
            local[id(loop.induction_var)] = dim.i64_const(index)
            iteration = Unroll(self.budget)
            if not count:
                result = iteration.visit(loop.body, local)
                continue
            carried = tuple(iteration.visit(value, local) for value in loop.yield_values)
            if count > 1:
                carried = tensor.unpack(tensor.pack(carried), tuple(value.type for value in carried))
        if not count:
            if start >= stop:
                raise transforms.LoweringError("ANE loop without a carry has an empty iteration domain")
            return result
        return tensor.pack(carried) if count > 1 else carried[0]

    def visit_Call(self, call, bindings):
        value = super().visit_Call(call, bindings)
        if isinstance(value.target, math.Binary) and value.type.dtype == expr.DType.i64:
            fold = INDEX_OPS.get(value.target.kind)
            if fold and all(isinstance(arg, expr.Constant) for arg in value.args):
                return dim.i64_const(fold(*(arg.value for arg in value.args)))
        return value


def has_loop(fn):
    return any(isinstance(node, core.LoopRegion) for node in core.collect_exprs(fn.body))


def expand_static_loops(module, root):
    """Replan memory on the expanded graph, preserving the checked call tree."""
    contexts = valuation.definitions(valuation.Context(module, root))
    if not any(has_loop(ctx.function) for ctx in contexts):
        return module
    expanded, entry = valuation.instantiate(module, root, None)
    budget = [analysis.NODE_BUDGET]
    rewritten = {}
    for ctx in valuation.definitions(valuation.Context(expanded, entry)):
        fn = ctx.function
        if has_loop(fn):
            body = Unroll(budget).visit(fn.body, {id(p): p for p in fn.params})
            rewritten[id(fn)] = replace(fn, body=body)
    for owner in core.module_definition_order(expanded):
        owner.replace_functions(rewritten.get(id(fn), fn) for fn in owner.functions)
    checked, fn = analysis.check_program(expanded, rewritten.get(id(entry), entry))
    return analysis.analyze(checked, fn, analysis="memory").module


__all__ = ["expand_static_loops"]
