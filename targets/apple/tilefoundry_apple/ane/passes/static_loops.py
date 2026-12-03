"""Expand constant HIR loops before allocating the H14 descriptor stream."""

from operator import add, floordiv, mod, mul, sub

from tilefoundry import analysis
from tilefoundry.analysis.check import NODE_BUDGET
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr
from tilefoundry.ir.core.visitor import BindingSubstitutionCloner
from tilefoundry.ir.dim import i64_const
from tilefoundry.ir.hir import math
from tilefoundry.ir.hir.tensor.tuple_get_item import pack, unpack
from tilefoundry.passes.transforms import LoweringError

INDEX_OPS = {
    expr.BinaryKind.ADD: add, expr.BinaryKind.SUB: sub, expr.BinaryKind.MUL: mul,
    expr.BinaryKind.FLOOR_DIV: floordiv, expr.BinaryKind.MOD: mod,
}


class Unroll(BindingSubstitutionCloner):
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
            raise LoweringError("ANE loops require constant bounds and a positive step")
        count = len(loop.yield_values)
        carried = tuple(self.visit(arg, bindings) for arg in loop.args[:count])
        captures = {id(p): self.visit(arg, bindings) for p, arg in loop.captures()}
        for index in range(start, stop, step):
            self.budget[0] -= 1
            if self.budget[0] < 0:
                raise LoweringError("ANE static loop expansion exceeds the analysis node budget")
            local = dict(captures)
            local.update((id(p), value) for p, value in zip(loop.params[:count], carried, strict=True))
            local[id(loop.induction_var)] = i64_const(index)
            iteration = Unroll(self.budget)
            if not count:
                result = iteration.visit(loop.body, local)
                continue
            carried = tuple(iteration.visit(value, local) for value in loop.yield_values)
            if count > 1:
                carried = unpack(pack(carried), tuple(value.type for value in carried))
        if not count:
            if start >= stop:
                raise LoweringError("ANE loop without a carry has an empty iteration domain")
            return result
        return pack(carried) if count > 1 else carried[0]

    def visit_Call(self, call, bindings):
        value = super().visit_Call(call, bindings)
        if isinstance(value.target, math.Binary) and value.type.dtype == expr.DType.i64:
            fold = INDEX_OPS.get(value.target.kind)
            if fold and all(isinstance(arg, expr.Constant) for arg in value.args):
                return i64_const(fold(*(arg.value for arg in value.args)))
        return value


def expand_static_loops(module, root):
    """Replan memory on the expanded graph, preserving the checked call tree."""
    def has_loop(fn):
        return any(isinstance(node, core.LoopRegion) for node in core.collect_exprs(fn.body))

    contexts = valuation.definitions(valuation.Context(module, root))
    if not any(has_loop(ctx.function) for ctx in contexts):
        return module
    expanded, entry = valuation.instantiate(module, root, None)
    budget = [NODE_BUDGET]
    for ctx in valuation.definitions(valuation.Context(expanded, entry)):
        fn = ctx.function
        if has_loop(fn):
            fn.body = Unroll(budget).visit(fn.body, {id(p): p for p in fn.params})
    checked, fn = analysis.check_program(expanded, entry)
    return analysis.analyze(checked, fn, analysis="memory").module
