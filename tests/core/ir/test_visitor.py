"""``tilefoundry.ir.core.visitor`` — Expr / Stmt visitor + mutator contract.

Every pass is written against these six guarantees, and a break in any of them
shows up in a pass's output rather than at its cause: class-name dispatch, an
untouched child stays *the same object* (so a pass rewriting one node cannot
silently deep-copy the tree), binding-site Vars are never handed to a generic
mutator, and a Stmt subclass missing from the rebuild tables is caught here
instead of dropping statements downstream; Expr dispatch and memoization are
separate, and unhandled Expr nodes fail explicitly.
"""

from __future__ import annotations

import gc

import pytest

from tilefoundry.ir import core, expr, types
from tilefoundry.ir.tir import memory


def _t() -> types.TensorType:
    return types.TensorType.from_scalar(expr.DType.f32, storage=expr.StorageKind.RMEM)


def _i32() -> types.TensorType:
    return types.TensorType.from_scalar(expr.DType.i32, storage=expr.StorageKind.RMEM)


class _OpA(expr.Op):
    pass


class _OpB(expr.Op):
    pass


def _var(name: str, t: types.TensorType | None = None) -> expr.Var:
    return expr.Var(type=t or _t(), name=name)


def _const(v: object, t: types.TensorType | None = None) -> expr.Constant:
    return expr.Constant(type=t or _t(), value=v)


def _call(op: expr.Op, *args: expr.Expr) -> expr.Call:
    return expr.Call(type=_t(), target=op, args=args)


def _eval_call(op: expr.Op, *args: expr.Expr) -> core.Evaluate:
    return core.Evaluate(callable=op, args=args)


def test_expr_visitor_dispatches_by_class_name_and_shares_unchanged_branches() -> None:
    """``visit_<ClassName>`` dispatch, in child order.

    ``visit_<ClassName>`` dispatch, in child order; a plain ExprCloner is the
    identity; and replacing one Var rebuilds its containing Call while sharing the
    siblings that were not touched.
    """
    visits = []

    class V(core.ExprVisitor[None]):
        def visit_Var(self, var, ctx):
            visits.append(("Var", var.name))

        def visit_Constant(self, c, ctx):
            visits.append(("Constant", c.value))

        def visit_Call(self, call, ctx):
            visits.append(("Call", type(call.target).__name__))
            self.visit_operands(call, ctx)

    tree = _call(_OpA(), _var("x"), _const(1.0))
    V().visit(tree)
    assert visits == [("Call", "_OpA"), ("Var", "x"), ("Constant", 1.0)]
    assert core.ExprCloner().visit(tree) is tree


def test_expr_cloner_shares_rewrite_results_for_shared_inputs() -> None:
    shared = _var("shared")
    tree = _call(_OpA(), shared, shared)

    class FreshVars(core.ExprCloner):
        def visit_Var(self, var: expr.Var, ctx) -> expr.Var:
            return _var(var.name)

    rewritten = FreshVars().visit(tree)
    assert rewritten.args[0] is not shared
    assert rewritten.args[1] is not shared
    assert rewritten.args[0] is rewritten.args[1]


def test_expr_visitor_memo_visits_shared_dag_once_and_returns_same_result() -> None:
    shared = _call(_OpA(), _var("shared"))
    tree = _call(_OpB(), shared, shared)

    class CountingVisitor(core.ExprVisitor[object]):
        def __init__(self) -> None:
            super().__init__()
            self.counts: dict[str, int] = {}

        def _count(self, node: expr.Expr) -> None:
            name = type(node).__name__
            self.counts[name] = self.counts.get(name, 0) + 1

        def visit_Var(self, var: expr.Var, ctx) -> str:
            self._count(var)
            return var.name

        def visit_Call(self, call: expr.Call, ctx) -> tuple[str, tuple[object, ...]]:
            self._count(call)
            return (
                type(call.target).__name__,
                tuple(self.visit(arg, ctx) for arg in call.args),
            )

    class CountingFunctor(expr.Functor[object]):
        def __init__(self) -> None:
            super().__init__()
            self.counts: dict[str, int] = {}

        def _count(self, node: expr.Expr) -> None:
            name = type(node).__name__
            self.counts[name] = self.counts.get(name, 0) + 1

        def visit_Var(self, var: expr.Var, ctx) -> str:
            self._count(var)
            return var.name

        def visit_Call(self, call: expr.Call, ctx) -> tuple[str, tuple[object, ...]]:
            self._count(call)
            return (
                type(call.target).__name__,
                tuple(self.visit(arg, ctx) for arg in call.args),
            )

    visitor = CountingVisitor()
    functor = CountingFunctor()
    assert visitor.visit(tree) == functor.visit(tree)
    assert visitor.counts == {"Call": 2, "Var": 1}
    assert functor.counts == {"Call": 3, "Var": 2}
    assert visitor.visit(shared) == ("_OpA", ("shared",))
    assert visitor.counts == {"Call": 2, "Var": 1}


def test_collected_postorder_visits_each_shared_expression_once() -> None:
    """The collected analysis path witnesses identity-DAG traversal directly."""
    shared = _call(_OpA(), _var("shared"))
    root = _call(_OpB(), shared, shared)

    ordered = core.collect_exprs(root)

    assert [type(node).__name__ for node in ordered] == ["Var", "Call", "Call"]
    assert ordered[1] is shared
    assert ordered[2] is root


def test_expr_visitor_pins_memo_expr_and_uses_explicit_function_root() -> None:
    node = _var("pinned")
    key = id(node)
    marker = object()

    class V(core.ExprVisitor[object]):
        def visit_Var(self, var: expr.Var, ctx) -> object:
            return marker

    visitor = V()
    assert visitor.visit(node) is marker
    del node
    gc.collect()
    for i in range(64):
        _var(f"replacement_{i}")

    pinned, result = visitor.memo[key]
    assert id(pinned) == key
    assert visitor.visit(pinned) is result is marker

    body = _var("body")
    root = core.Function.from_parts(name="root", params=(), body=body, return_type=body.type)
    other_body = _var("other_body")
    other = core.Function.from_parts(name="other", params=(), body=other_body, return_type=other_body.type)
    rooted = V(root_function=root)
    assert rooted.can_visit_function_body(root)
    assert not rooted.can_visit_function_body(other)
    assert rooted.visit_function_body(root) is marker
    assert rooted.visit_function_body(other) is None
    other_enabled = V(visit_other_functions=True, root_function=root)
    assert other_enabled.can_visit_function_body(other)
    assert other_enabled.visit_function_body(other) is marker


def test_expr_functor_requires_explicit_handler_for_unknown_expr() -> None:
    shape = core.ShapeOf(type=_i32(), param=_var("x"), axis=0)
    with pytest.raises(NotImplementedError, match="ShapeOf"):
        core.ExprVisitor().visit(shape)

    x = _var("x")
    y = _var("y")
    sub = _call(_OpA(), x, y)
    top = _call(_OpB(), sub, _const(2.0))

    class OnlyReplaceY(core.ExprCloner):
        def visit_Var(self, var, ctx):
            return _var("y2") if var.name == "y" else var

    out = OnlyReplaceY().visit(top)
    assert out is not top
    assert out.args[0] is not sub
    assert out.args[0].args[0] is x
    assert out.args[1] is top.args[1]


def test_expr_cloner_skips_loop_region_binding_vars() -> None:
    """Binding-site Vars are not exposed to a generic ExprCloner.

    Binding-site Vars (``induction_var`` / ``params``) are not
    exposed to a generic ExprCloner (would otherwise be type-illegal).
    """
    ind = _var("i", _i32())
    carried = (_var("a"), _var("b"))
    init = (_var("a0"), _var("b0"))
    region = core.LoopRegion(
        type=_t(),
        induction_var=ind,
        params=carried,
        args=init,
        body=_var("out"),
        yield_values=(_var("y0"), _var("y1")),
        extent=1,
        step=1,
    )

    replaced: list[str] = []

    class ToConst(core.ExprCloner):
        def visit_Var(self, var, ctx):
            replaced.append(var.name)
            return _const(0.0)

    out = ToConst().visit(region)
    assert out.induction_var is ind and out.params is carried
    assert isinstance(out.body, expr.Constant)

    assert "i" not in replaced and "a" not in replaced and "b" not in replaced
    assert "a0" in replaced and "b0" in replaced
    assert all(isinstance(e, expr.Constant) for e in out.args)


def _simple_for_body() -> core.For:
    i = _var("i", _i32())
    body = core.Sequential(
        body=(
            _eval_call(memory.Copy(), _var("src"), _var("dst")),
            _eval_call(memory.Fill(), _var("t"), _const(0.0)),
        )
    )
    return core.For(
        induction_var=i,
        start=_const(0, _i32()),
        stop=_const(16, _i32()),
        step=_const(1, _i32()),
        body=body,
    )


def test_stmt_walk_stays_in_the_stmt_tree_and_shares_unchanged_siblings() -> None:
    """``StmtVisitor`` walks child Stmts only.

    ``StmtVisitor`` walks child Stmts only — embedded Expr fields are NOT
    traversed (use ``StmtExprMutator`` for that) — and replacing one
    ``Evaluate(Copy)`` rebuilds the For body while sharing the untouched
    ``Evaluate(Fill)`` sibling.
    """
    seen: list[str] = []
    visited_vars: list[str] = []

    class V(core.StmtVisitor[None]):
        def visit_Evaluate(self, stmt, ctx=None):
            seen.append(type(stmt.callable).__name__)

        def visit_For(self, stmt, ctx=None):
            seen.append("For")
            self.generic_visit(stmt, ctx)

        def visit_Var(self, var, ctx=None):
            visited_vars.append(var.name)

    V().visit(_simple_for_body())
    assert seen == ["For", "Copy", "Fill"]
    assert visited_vars == []

    s = _simple_for_body()

    class ReplaceCopy(core.StmtMutator):
        def visit_Evaluate(self, stmt):
            if isinstance(stmt.callable, memory.Copy):
                return _eval_call(memory.Copy(), _var("new_src"), stmt.args[1])
            return stmt

    out = ReplaceCopy().visit(s)
    assert out is not s
    changed, unchanged = out.body
    assert changed is not s.body[0]
    assert unchanged is s.body[1]


def test_stmt_expr_visitor_reads_control_fields_before_bodies_and_keeps_each_use() -> None:
    """Read statement expressions in field order, excluding binding-site Vars.

    [visitor-mutator §5](docs/spec/visitor-mutator.md#5-stmtvisitort--stmtexprvisitort--stmtmutator)
    """
    start, stop, step = (_const(value, _i32()) for value in (0, 8, 2))
    value, binder = _const(7, _i32()), _var("bound", _i32())
    condition = _var("condition", types.TensorType.from_scalar(expr.DType.from_name("bool")))
    statement = core.For(
        induction_var=_var("i", _i32()),
        start=start,
        stop=stop,
        step=step,
        body=core.Sequential((
            core.LetStmt(var=binder, value=value),
            core.If(
                cond=condition,
                then_body=core.Sequential((
                    core.While(cond=condition, body=core.Sequential(())),
                )),
                else_body=core.Sequential(()),
            ),
        )),
    )

    class ReadExpressions(core.StmtExprVisitor):
        def visit_expr(self, node, ctx=None):
            ctx.append(node)
            return super().visit_expr(node, ctx)

    seen = []
    ReadExpressions().visit(statement, seen)
    expected = [start, stop, step, value, condition, condition]
    assert all(node is not binder for node in seen)
    assert len(seen) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(seen, expected, strict=True))


def test_stmt_expr_mutator_rewrites_expr_fields_tuples_and_function_ref_leaf() -> None:
    """Test stmt expr mutator rewrites expr fields tuples and FunctionRef leaf.

    Rewrites scalar Expr fields (``For.stop``) and tuple Expr fields
    (``Evaluate.args``) with partial-share semantics, and visits an ``Evaluate``
    whose callable is a ``FunctionRef`` (an Expr leaf) without error — guarding
    against a missing FunctionRef branch in the Expr child/rebuild tables.
    """
    s = _simple_for_body()

    class RewriteConst(core.StmtExprMutator):
        def visit_Constant(self, c, ctx):
            return expr.Constant(type=c.type, value=32) if c.value == 16 else c

    out = RewriteConst().visit_stmt(s)
    assert out.stop.value == 32
    assert out.start is s.start and out.step is s.step

    a, b, c = _var("a"), _var("b"), _var("c")
    ref = core.FunctionRef((), "callee")
    call_stmt = core.Evaluate(callable=ref, args=(a, b, c))

    assert core.StmtExprMutator().visit_stmt(call_stmt) is call_stmt

    class ReplaceB(core.StmtExprMutator):
        def visit_Var(self, var, ctx):
            return _var("b2") if var.name == "b" else var

    out = ReplaceB().visit_stmt(call_stmt)
    assert out.callable is ref
    assert out.args[0] is a and out.args[2] is c
    assert out.args[1] is not b


def test_prim_function_walk_and_identity_preserving_rewrite() -> None:
    """``walk_prim_function`` is read-only.

    ``walk_prim_function`` is read-only; ``rewrite_prim_function`` with a
    no-op mutator returns the original PrimFunction.
    """
    seen: list[str] = []
    s = _simple_for_body()
    pf = core.PrimFunction(name="foo", params=(), body=core.Sequential(body=(s,)))

    class V(core.StmtVisitor[None]):
        def visit_For(self, stmt, ctx=None):
            seen.append("For")

    core.walk_prim_function(V(), pf)
    assert seen == ["For"]
    assert core.rewrite_prim_function(core.StmtMutator(), pf) is pf


def test_an_expr_visitor_reads_a_type_only_when_handed_one() -> None:
    """``node.type`` is not walked; a type handed to ``visit`` reaches the type handlers."""

    class Dims(core.ExprWalker[None]):
        def __init__(self):
            super().__init__()
            self.dims = []

        def visit_dim(self, entry, ctx):
            self.dims.append(entry)

    var = expr.Var("x", type=types.TensorType.from_shape((4, 8), storage=expr.StorageKind.RMEM))
    walker = Dims()
    walker.visit(var)
    assert walker.dims == []
    walker.clear()
    walker.visit(var.type)
    assert walker.dims == [4, 8, 4, 8, 8, 1]
    assert walker.root_expr is None and not walker.memo
