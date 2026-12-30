"""Type inference of the statements of one TIR function."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import combinations

from tilefoundry import target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, dim, expr, pattern, types, utils

from .context import TypeInferContext
from .instruction import RefusalError, check_call
from .layouts import require_layouts
from .registry import registry
from .visitor import TypeInferVisitor


def canonical(type_):
    return utils.canonical(dim.canonicalize_dims(type_))


def is_selection(value):
    return isinstance(value, expr.Call) and getattr(value.target, "result_rule", None) == "field"


def require_variable(value, type_, ctx):
    needs_binding = (
        isinstance(type_, (types.TupleType, types.ObjectType))
        or (isinstance(type_, types.TensorType) and type_.shape)
        or (isinstance(value, expr.Call) and getattr(value.target, "result_rule", None) == "view")
    )
    if needs_binding and not isinstance(value, (expr.Var, expr.Constant)):
        ctx.error(value, "bind this value with a LetStmt and use its Var")


def require_mesh(mesh, call, ctx):
    meshes = ctx.enclosing_meshes()
    topologies = utils.topology_names(mesh)
    for first, last in combinations(range(len(meshes) + 1), 2):
        try:
            scope = utils.from_meshes(*meshes[first:last])
            scope_topologies = utils.topology_names(scope)
            if scope_topologies != topologies:
                parts = tuple(
                    utils.topology_mesh(scope, name) for name in scope_topologies if name in topologies
                )
                if len(parts) != len(topologies):
                    continue
                scope = parts[0] if len(parts) == 1 else utils.from_meshes(*parts)
            if utils.same_mesh(mesh, scope):
                return
        except ValueError:
            continue
    for param in ctx.function.params:
        layout = getattr(param.type, "layout", None)
        if isinstance(layout, types.ShardLayout) and layout.mesh == mesh:
            return
    ctx.error(call, f"ShardLayout references mesh {mesh!r} that is not in current MeshScope stack nor bound by any param")


class ValueInference(TypeInferVisitor):
    """Type a TIR value using the enclosing statement's bindings."""

    def visit(self, node, ctx):
        if not isinstance(node, expr.Expr):
            ctx.error(ctx.owner, f"non-IR node {type(node).__name__}")
        return super().visit(node, ctx)

    def visit_leaf_Var(self, var, operands, ctx):
        ctx.error(var, f"{var.name} is used outside the scope that binds it")

    def visit_leaf_Call(self, call, arg_types, ctx):
        for info in expr.parameters_of(type(call.target)):
            if info.kind != "attribute":
                continue
            layout = getattr(call.target, info.name, None)
            if isinstance(layout, types.ShardLayout):
                require_mesh(layout.mesh, call, ctx)
        return super().visit_leaf_Call(call, arg_types, ctx)

    def visit_operands(self, node, ctx):
        held = super().visit_operands(node, ctx)
        for index, (child, type_) in enumerate(zip(core.expr_children(node), held, strict=True)):
            if isinstance(node, expr.Tuple) or (
                isinstance(node, expr.Call) and (is_selection(child) or (index == 0 and is_selection(node)))
            ):
                require_variable(child, type_, ctx)
        return held


class StatementInference(core.StmtVisitor[None]):
    """Keep lexical bindings, and remember every Var bound in the function."""

    def __init__(self, ctx):
        self.bindings = ctx.memo
        self.bound = set(self.bindings)
        self.values = ValueInference(owns_body=False)

    def value_context(self, stmt, ctx):
        """Discard expression results between statements while retaining visible Vars."""
        return replace(ctx, owner=stmt, parent=ctx, memo=ctx.memo.copy())

    @contextmanager
    def bind(self, var, stmt, ctx):
        key = id(var)
        if key in self.bound:
            ctx.error(stmt, f"binding {var.name!r} must use a fresh Var")
        self.bound.add(key)
        require_layouts(var, var.type)
        self.bindings[key] = (var, var.type)
        try:
            yield
        finally:
            del self.bindings[key]

    def visit_Sequential(self, stmt, ctx):
        with ExitStack() as bindings:
            for child in stmt.body:
                self.visit(child, ctx)
                if isinstance(child, (core.Allocate, core.LetStmt)):
                    bindings.enter_context(self.bind(child.var, child, ctx))

    def visit_Allocate(self, stmt, ctx):
        var = stmt.var
        if not isinstance(var.type, types.TensorType):
            ctx.error(stmt, f"binding {var.name!r} must have a TensorType")
        if var.type.storage is expr.StorageKind.UMAT:
            ctx.error(stmt, f"binding {var.name!r} has unmaterialized storage (storage=umat)")

    def visit_LetStmt(self, stmt, ctx):
        value = stmt.value
        type_ = self.values.visit(value, self.value_context(stmt, ctx))
        if isinstance(value, expr.Var) and isinstance(type_, types.TensorType) and type_.storage is not expr.StorageKind.UMAT:
            ctx.error(stmt, f"{stmt.var.name!r} cannot alias a stored tensor Var {value.name!r}")
        if canonical(stmt.var.type) != type_:
            ctx.error(stmt, f"binding {stmt.var.name!r}: var.type {stmt.var.type} != value.type {type_}")

    def scalar(self, value, ctx, what, *dtypes):
        type_ = self.values.visit(value, ctx)
        if not (isinstance(type_, types.TensorType) and not type_.shape and type_.dtype in dtypes):
            ctx.error(ctx.owner, f"{what}, got {type_}")

    def visit_For(self, stmt, ctx):
        values = self.value_context(stmt, ctx)
        dtypes = (expr.DType.i32, expr.DType.i64)
        for field in ("start", "stop", "step"):
            self.scalar(getattr(stmt, field), values, f"For.{field} must be rank-0 integer", *dtypes)
        if (step := expr.static_dim_value(stmt.step)) is not None and step < 1:
            ctx.error(stmt, f"For.step must be at least 1, got {step}")
        with self.bind(stmt.induction_var, stmt, ctx):
            self.scalar(stmt.induction_var, self.value_context(stmt, ctx), "For.induction_var must be rank-0 integer", *dtypes)
            self.visit(stmt.body, ctx.enter_region(stmt))

    def visit_While(self, stmt, ctx):
        self.scalar(stmt.cond, self.value_context(stmt, ctx), "condition must be rank-0 bool", expr.DType.bool)
        self.visit(stmt.body, ctx)

    def visit_If(self, stmt, ctx):
        self.scalar(stmt.cond, self.value_context(stmt, ctx), "condition must be rank-0 bool", expr.DType.bool)
        self.visit(stmt.then_body, ctx)
        self.visit(stmt.else_body, ctx)

    def visit_MeshScope(self, stmt, ctx):
        if ctx.function.target is not None:
            facts = ctx.function.target.get_facts(target.TopologyFacts)
            supported = tuple(topology.name for topology in facts.topologies)
            for topology in stmt.mesh.topologies if supported else ():
                name = types.topology_name(topology)
                if name not in supported:
                    ctx.error(stmt, f"in {ctx.function.name!r}: topology {name!r} is unsupported; target supports {{{', '.join(supported)}}}")
        with self.bind(stmt.binding, stmt, ctx):
            try:
                inner = ctx.enter_region(stmt)
            except ValueError as error:
                ctx.error(stmt, str(error))
            self.visit(stmt.body, inner)

    def visit_Return(self, stmt, ctx):
        return None

    def visit_Evaluate(self, stmt, ctx):
        """A host-call wrapper carries a static callee and owns its statement rule."""
        inner = self.value_context(stmt, ctx)
        op = stmt.callable
        rule = (
            registry.get(type(op), None)
            if isinstance(op, expr.Op) and expr.schema_of(type(op)) is None
            else None
        )
        for arg in stmt.args[1:] if rule is not None else stmt.args:
            require_variable(arg, self.values.visit(arg, inner), inner)
        if isinstance(op, core.FunctionRef):
            self.call_function(stmt, inner)
        elif rule is not None:
            if rule(stmt, inner).type != types.TupleType.Void:
                inner.error(stmt, "a statement invocation must return Void")
        elif isinstance(op, expr.Op):
            try:
                check_call(op, stmt.args, inner.mesh_scope, ctx=inner)
            except RefusalError as error:
                raise expr.VerifyError(str(error)) from error
        else:
            inner.error(stmt, f"non-IR node {type(op).__name__}")

    def call_function(self, stmt, ctx):
        ref = stmt.callable
        label = f"Evaluate({ref.qualified_name})"
        if ctx.module is None:
            ctx.error(stmt, f"{label} requires module context")
        try:
            ref.check_indices(tuple(ctx.type_of(index) for index in ref.indices(stmt.args)))
            callee = ctx.enter_reference(ref).function
        except ValueError as error:
            ctx.error(stmt, str(error))
        if not isinstance(callee, core.PrimFunction):
            ctx.error(stmt, f"{label}: callee {callee.name!r} is not a PrimFunction")
        params = tuple(param for param in callee.params if ref.name is not None or not param.is_const)
        match_signature(stmt, ref.arguments(stmt.args), params, label, ctx)

    def generic_visit(self, stmt, ctx):
        rule = registry.get(type(stmt), None)
        if rule is None:
            ctx.error(stmt, f"no typeinfer registered for {type(stmt).__name__}")
        inner = self.value_context(stmt, ctx)
        for name in core.stmt_expr_fields(stmt):
            value = getattr(stmt, name)
            if not isinstance(value, expr.Op):
                self.values.visit(value, inner)
        rule(stmt, inner)


def match_signature(stmt, args, params, label, ctx, *, kind="arg"):
    """Compare invocation arguments to the parameters the callee exposes."""
    if len(args) != len(params):
        ctx.error(stmt, f"{label}: {kind} count {len(args)} != param count {len(params)}")
    for index, (arg, param) in enumerate(zip(args, params, strict=True)):
        arg_type = ctx.type_of(arg)
        if canonical(arg_type) != canonical(param.type):
            ctx.error(stmt, f"{label}: {kind}[{index}] type {arg_type} != param {param.name!r} type {param.type}")


def infer_prim_function(fn: core.PrimFunction, ctx: valuation.Context | None = None) -> None:
    """Check the primitive function and infer each body in its own scope."""
    if fn.source_file is not None and (fn.variants or fn.body.body):
        raise expr.VerifyError(
            f"PrimFunction {fn.name!r}: a function with source_file has no statements and no variants"
        )
    for variant in fn.variants:
        if len(variant.specializations) != 1 or not isinstance(variant.specializations[0], pattern.Range):
            raise expr.VerifyError(f"PrimFunction {fn.name!r}: each variant must have one pattern.Range")
        subject = variant.specializations[0].dim_var
        if pattern.locate_dim_var(fn.params, subject) is None:
            raise expr.VerifyError(
                f"PrimFunction {fn.name!r}: specialization subject {subject!r} cannot be derived from parameters"
            )
        infer_prim_function(variant, ctx)

    for param in fn.params:
        require_layouts(param, param.type)
    function_target = fn.target if fn.target is not None or ctx is None else ctx.target
    inner = TypeInferContext(
        module=None if ctx is None else ctx.module,
        function=fn,
        owner=fn.body,
        target=function_target,
        topologies=None if ctx is None else ctx.topologies,
        memo={id(param): (param, param.type) for param in fn.params},
    )
    StatementInference(inner).visit(fn.body, inner)


__all__ = ["infer_prim_function", "match_signature"]
