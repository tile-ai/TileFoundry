"""Type inference over expressions, functions, and authored regions."""

from __future__ import annotations

import typing
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import combinations

from tilefoundry import services
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, dim, expr, pattern, types, utils
from tilefoundry.ir.types import int_tuple

from .context import TypeInferContext, TypeInferResults
from .instruction import RefusalError, match_declaration
from .layouts import require_layouts
from .reachability import check_input_reachability
from .registry import registry
from .shard_propagate import induction_type, unite, unite_varying, varying_operands
from .signatures import check_partition, check_return_dims, check_signature_dims, check_variant


def require_axis_groups(node, type_, ctx):
    for tensor in utils.tensor_types(type_):
        if tensor.layout is not None:
            try:
                int_tuple.compatible_profile(tensor.layout.shape, tensor.shape)
            except ValueError as error:
                ctx.error(node, str(error))


def loop_range(start, stop, step) -> tuple[int, int] | None:
    """The half-open range of an index from *start* by *step* while below *stop*, or None.

    It is known for a constant step of at least 1: from the least start to one below
    the greatest stop, as ``dim_range`` bounds them, when that range holds a value.
    """
    value = expr.static_dim_value(step)
    if value is None or value <= 0:
        return None
    try:
        first, last = services.dim_range(start), services.dim_range(stop)
    except (NotImplementedError, ArithmeticError, TypeError, ValueError):
        return None
    if first is None or last is None or first[0] >= last[1] - 1:
        return None
    return first[0], last[1] - 1


def record_range(node: expr.Expr, results: TypeInferResults) -> None:
    """Replace one expression's derived range with this inference result."""
    if results.value_range is None:
        node.detach_metadata(expr.RangeMetadata)
    else:
        node.attach_metadata(expr.RangeMetadata(*results.value_range))


def target_rule(op_cls: type, ctx: TypeInferContext):
    """The rule registered for this Op under the walk's Target, if any."""
    target = ctx.resolve_target()
    if target is None:
        return None
    return registry.get((type(target), op_cls), None)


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


class TypeInferVisitor(core.StmtExprVisitor[types.Type], valuation.Visitor[types.Type]):
    """Infer expressions and check statements in one lexical context."""

    def __init__(self, *, owns_body: bool = True, ranges: bool = False) -> None:
        self.owns_body = owns_body
        self.ranges = ranges

    def visit(self, node, ctx: TypeInferContext) -> types.Type:
        if isinstance(node, core.Stmt):
            return core.StmtVisitor.visit(self, node, ctx)
        hit = ctx.memo.get(id(node))
        if hit is None:
            inner = self.on_call_start(node, ctx) if isinstance(node, expr.Call) else ctx
            name = type(node).__name__
            leaf = getattr(self, f"visit_leaf_{name}", None)
            if leaf is not None:
                result = leaf(node, self.visit_operands(node, ctx), inner)
            elif (method := getattr(self, f"visit_{name}", None)) is not None:
                result = method(node, inner)
            else:
                result = self.default_visit_leaf(node, (), inner)
        else:
            result = hit[1]
        results = result if isinstance(result, TypeInferResults) else TypeInferResults(result)
        held = dim.canonicalize_dims(results.type)
        if (
            hit is None
            and isinstance(node, expr.Call)
            and not isinstance(node.target, core.FunctionRef)
            and getattr(node.target, "result_rule", None) != "stated"
        ):
            try:
                held = unite_varying(node, held, ctx)
            except ValueError as error:
                ctx.error(node, str(error))
        held = utils.canonical(held)
        require_layouts(node, held)
        if isinstance(node, expr.Call):
            require_axis_groups(node, held, ctx)
        ctx.remember(node, held)
        if not ctx.read_only:
            if self.owns_body:
                node.retype(held)
            if self.ranges and hit is None:
                record_range(node, results)
        return held

    def visit_expr(self, node, ctx):
        if not isinstance(node, expr.Expr):
            if ctx.bound_vars is None and isinstance(node, core.Stmt):
                core.expr_children(node)
            ctx.error(ctx.owner, f"non-IR node {type(node).__name__}")
        return self.visit(node, ctx)

    def visit_operands(self, node: expr.Expr, ctx: TypeInferContext) -> tuple[types.Type, ...]:
        children = core.expr_children(node)
        held = tuple(
            types.TensorType.from_umat_scalar() if isinstance(child, expr.DimVar) else self.visit_expr(child, ctx)
            for child in children
        )
        if ctx.bound_vars is not None:
            for index, (child, type_) in enumerate(zip(children, held, strict=True)):
                if isinstance(node, expr.Tuple) or (
                    isinstance(node, expr.Call) and (is_selection(child) or (index == 0 and is_selection(node)))
                ):
                    require_variable(child, type_, ctx)
        return held

    def visit_leaf_Var(self, var: expr.Var, operands, ctx: TypeInferContext) -> types.Type:
        if ctx.bound_vars is not None:
            ctx.error(var, f"{var.name} is used outside the scope that binds it")
        return var.type

    def visit_leaf_Constant(self, c: expr.Constant, operands, ctx: TypeInferContext) -> types.Type:
        return c.type

    def visit_leaf_Call(self, call: expr.Call, arg_types, ctx: TypeInferContext) -> types.Type:
        target = call.target
        if ctx.bound_vars is not None:
            for info in expr.parameters_of(type(target)):
                if info.kind == "attribute":
                    layout = getattr(target, info.name, None)
                    if isinstance(layout, types.ShardLayout):
                        require_mesh(layout.mesh, call, ctx)
        if isinstance(target, core.FunctionRef):
            try:
                target.check_indices(target.indices(arg_types))
                arg_types = target.arguments(arg_types)
                callee_ctx = ctx.callee_context(call)
                check_input_reachability(callee_ctx.function, arg_types, ctx.mesh_scope, ctx)
            except (KeyError, ValueError) as error:
                ctx.error(call, str(error))
            return self.call_function(call, arg_types, ctx, callee_ctx)
        op_cls = type(target)
        fn = target_rule(op_cls, ctx) or registry.get(op_cls, None)
        try:
            bindings, issue = match_declaration(target, arg_types, ctx, has_rule=fn is not None)
            if issue is None:
                check_input_reachability(target, arg_types, ctx.mesh_scope, ctx)
        except RefusalError as error:
            ctx.error(call, str(error), cause=error)
        except ValueError as error:
            ctx.error(call, str(error))

        if issue is not None:
            if ctx.instruction_bindings is not None:
                ctx.instruction_bindings.update(bindings)
            if fn is None:
                return types.TupleType.Void
            if issue.tiles != arg_types:
                args = tuple(
                    arg if isinstance(arg, expr.Constant) else expr.Var(param.name, type=tile)
                    for arg, param, tile in zip(call.args, issue.params, issue.tiles, strict=True)
                )
                call = replace(call, args=args)
                ctx = replace(ctx, memo={id(arg): (arg, tile) for arg, tile in zip(args, issue.tiles, strict=True)})
        if fn is None:
            ctx.error(call, f"no typeinfer registered for {op_cls.__name__}")
        try:
            return fn(call, ctx)
        except expr.IRError:
            raise
        except ValueError as error:
            ctx.error(call, str(error))

    def call_function(
        self,
        call: expr.Call,
        arg_types: tuple[types.Type, ...],
        ctx: TypeInferContext,
        callee_ctx: valuation.Context,
    ) -> types.Type:
        callee = callee_ctx.function
        child = call.target.name is None
        supplied = tuple(param for param in callee.params if not (child and param.is_const))
        if len(arg_types) != len(supplied):
            kind = "activation(s)" if child else "parameter(s)"
            ctx.error(
                call,
                f"hir Function call {callee.name!r}: arity mismatch — "
                f"callee declares {len(supplied)} {kind}, call passed {len(arg_types)}",
            )

        caller_target = ctx.resolve_target()
        inherits = caller_target is not None and (callee_ctx.module is None or callee_ctx.module.target is None)
        given = iter(enumerate(arg_types))
        memo = {}
        for param in callee.params:
            if child and param.is_const:
                memo[id(param)] = (param, param.type)
                continue
            index, arg_type = next(given)
            declared = (
                utils.owner_annotation(param.annotation, caller_target.storage_owners) if inherits else param.annotation
            )
            if not utils.types_compatible(declared, arg_type):
                varying = utils.varying_axis(declared, arg_type)
                ctx.error(
                    call,
                    f"argument {index} is Varying on {varying[0]}; parameter {param.name} is Broadcast. "
                    f"Write the parameter as {varying[1]}, or state equal copies with tf.bitcast"
                    if varying
                    else f"hir Function call {callee.name!r}: arg {index} type mismatch — "
                    f"callee param {param.name!r} expects {declared!r}, got {arg_type!r}",
                )
            memo[id(param)] = (param, arg_type)

        if callee.body is None or callee.variants:
            return (
                utils.owner_annotation(callee.return_type, caller_target.storage_owners)
                if inherits
                else callee.return_type
            )

        for param, arg_type in memo.values():
            require_layouts(param, arg_type)
        inner = replace(callee_ctx, function=callee, owner=callee, parent=None, call_site=None, memo=memo, read_only=True)
        context = (
            None
            if inner.module is None
            else (id(inner.module), inner.target, inner.topologies)
        )
        key = (id(callee), arg_types, ctx.mesh_scope, context)
        cached = ctx.instantiated_memo.get(key)
        if cached is not None:
            return cached
        result = self.visit(callee.body, inner)
        ctx.remember_instance(key, result)
        return result


    def visit_leaf_Tuple(self, tup: expr.Tuple, operands, ctx: TypeInferContext) -> types.Type:
        """Visit Tuple.

        Structural: the field types of the (possibly just-elaborated)
        elements, never the node's own stamped ``.type`` ([hir §1.1](docs/spec/hir.md#11-function)).
        """
        return types.TupleType(fields=operands)

    def region_memo(
        self, region: core.LoopRegion | core.MeshRegion, ctx: TypeInferContext
    ) -> dict[int, tuple[expr.Expr, types.Type]]:
        """Infer arguments and bind each region parameter to its argument's type.

        A region parameter has no type of its own: it is the value its argument
        takes as the region is entered, so a type stored on it by an earlier
        walk does not constrain this one. A walk that owns the body stores the
        entry type on every parameter, captures the body never reads included.
        """
        arg_types = tuple(self.visit(arg, ctx) for arg in region.args)

        valuation.check_region_isolated(region, ctx)
        bindings = {}
        for param, arg_type in zip(region.params, arg_types, strict=True):
            require_layouts(param, arg_type)
            if self.owns_body and not ctx.read_only:
                param.restamp(param.annotation, arg_type)
            bindings[id(param)] = (param, arg_type)
        return {**ctx.memo, **bindings}

    def visit_LoopRegion(self, region: core.LoopRegion, ctx: TypeInferContext) -> types.Type:
        """Infer a loop after binding its induction and carried variables.

        The entry values give the carried types and the result, so a loop that
        runs no iteration has the type it was entered with. Each yielded value
        must fit the entry type of the parameter it carries into; a yield that
        is more specific does not change that type.
        """
        for bound in (region.start, region.extent, region.step):
            if isinstance(bound, expr.Expr):
                self.visit(bound, ctx)
        if len(region.yield_values) > len(region.params):
            ctx.error(
                region,
                f"LoopRegion yields {len(region.yield_values)} values but has "
                f"{len(region.params)} params",
            )
        memo = self.region_memo(region, ctx)
        owners = ctx.target.storage_owners if ctx.target is not None else tilefoundry_target.StorageOwners()
        index_type = induction_type(
            (region.start, region.extent, region.step), region.induction_var.type, owners, ctx.type_of
        )
        require_layouts(region.induction_var, index_type)
        memo[id(region.induction_var)] = (region.induction_var, index_type)
        if self.ranges and not ctx.read_only:
            record_range(
                region.induction_var,
                TypeInferResults(
                    index_type, value_range=loop_range(region.start, region.extent, region.step)
                ),
            )
        ctx = replace(ctx.enter_region(region), memo=memo)
        body_type = self.visit(region.body, ctx)
        carried = region.params[: len(region.yield_values)]
        for index, (phi, y) in enumerate(zip(carried, region.yield_values, strict=True)):
            entry_type = memo[id(phi)][1]
            yield_type = self.visit(y, ctx)
            if not utils.types_compatible(entry_type, yield_type):
                hint = ""
                for entry, yielded in zip(
                    utils.tensor_types(entry_type), utils.tensor_types(yield_type)
                ):
                    states = tuple(utils.attrs_by_axis(t) for t in (entry, yielded))
                    for key in states[0].keys() | states[1].keys():
                        before, after = (state.get(key, types.Broadcast()) for state in states)
                        if before != after:
                            labels = {types.Broadcast(): "B", types.Varying(): "V"}
                            hint = (
                                f": mesh axis {key} enters {labels.get(before, repr(before))} "
                                f"and leaves {labels.get(after, repr(after))}"
                            )
                            if (before, after) == (types.Broadcast(), types.Varying()):
                                hint += f"; write the target as {utils.varying_axis(entry, yielded)[1]}"
                            break
                    if hint:
                        break
                ctx.error(
                    region, f"LoopRegion yield {index} type mismatch for param {phi.name!r}{hint}"
                )
        if not carried:
            return body_type
        result = (
            self.visit(carried[0], ctx)
            if len(carried) == 1
            else types.TupleType(fields=tuple(self.visit(phi, ctx) for phi in carried))
        )
        if ctx.target is None:
            return result
        return unite(result, varying_operands((index_type,)), any_storage=False, owners=owners)

    def visit_MeshRegion(self, node: core.MeshRegion, ctx: TypeInferContext) -> types.Type:
        """Type a region against the units in force inside it.

        Entering a scope composes it onto the mesh in force, so the body reads
        the whole nesting. The resulting mesh goes down on a child context, so
        the caller's own scope survives the recursion. The region types as its
        body does: who runs the work is not a fact about the shape of what it
        produced, and what one unit costs is cost's question.
        """
        memo = self.region_memo(node, ctx)
        try:
            entered = ctx.enter_region(node)
        except ValueError as error:
            ctx.error(node, str(error))
        return self.visit(node.body, replace(entered, memo=memo))

    def visit_Function(self, fn: core.Function, ctx: TypeInferContext) -> types.Type:
        """Refresh one complete function after binding its parameter types."""
        ctx = replace(ctx, function=fn, owner=fn)
        if not all(isinstance(param, expr.Var) for param in fn.params):
            ctx.error(fn, f"hir Function {fn.name!r}: params must be Vars")
        inputs = check_signature_dims(fn, ctx)
        if fn.body is not None:
            if fn.variants:
                ctx.error(fn, "a function with variants must have no body (a dispatch prototype's body is None / `pass`)")
            if not isinstance(fn.body, expr.Expr):
                ctx.error(fn, f"body must be an Expr or None, got {type(fn.body).__name__}")
        for param in fn.params:
            require_axis_groups(param, param.annotation, ctx)
        memo = {
            id(param): ctx.memo[id(param)]
            if id(param) in ctx.memo
            else (param, types.bind_annotation(param.type))
            for param in fn.params
        }
        for param, param_type in memo.values():
            require_layouts(param, param_type)
            if self.owns_body and not ctx.read_only:
                param.restamp(param.annotation, param_type)
        if fn.body is not None:
            body_type = self.visit(fn.body, replace(ctx, memo=memo))
            if self.owns_body and not ctx.read_only and body_type != fn.return_type:
                check_return_dims(fn, body_type, inputs, ctx)
        signatures = set()
        for nested in fn.variants:
            check_variant(fn, nested, signatures, ctx)
            self.visit(nested, ctx)
        if fn.variants:
            check_partition(fn, inputs, ctx)
        return types.callable_type_for(fn.params, fn.return_type)

    def visit_leaf_ShapeOf(self, shape_of: core.ShapeOf, operands, ctx: TypeInferContext) -> types.Type:
        """Read one in-scope tensor axis as an i32 runtime extent."""
        param, axis = shape_of.param, shape_of.axis
        if not isinstance(param, expr.Var):
            ctx.error(shape_of, f"ShapeOf.param must be a Var, got {type(param).__name__}")
        if type(axis) is not int or axis < 0:
            ctx.error(shape_of, f"ShapeOf.axis must be a non-negative int, got {axis!r}")
        type_ = self.visit(param, ctx)
        if not isinstance(type_, types.TensorType) or axis >= len(type_.shape):
            ctx.error(shape_of, f"ShapeOf axis {axis} is out of range for {param.name!r}")
        return types.TensorType.from_scalar(expr.DType.i32, storage=expr.StorageKind.RMEM)

    def visit_PrimFunction(self, fn: core.PrimFunction, ctx: TypeInferContext) -> types.Type:
        """Infer the body and variants under the primitive function's bindings."""
        if fn.source_file is not None and (fn.variants or fn.body.body):
            raise expr.IRError(
                f"PrimFunction {fn.name!r}: a function with source_file has no statements and no variants"
            )
        for variant in fn.variants:
            if len(variant.specializations) != 1 or not isinstance(variant.specializations[0], pattern.Range):
                raise expr.IRError(f"PrimFunction {fn.name!r}: each variant must have one pattern.Range")
            subject = variant.specializations[0].dim_var
            if pattern.locate_dim_var(fn.params, subject) is None:
                raise expr.IRError(
                    f"PrimFunction {fn.name!r}: specialization subject {subject!r} cannot be derived from parameters"
                )
            self.visit(variant, ctx)

        for param in fn.params:
            require_layouts(param, param.type)
        function_target = fn.target if fn.target is not None else ctx.target
        memo = {id(param): (param, param.type) for param in fn.params}
        inner = TypeInferContext(
            module=ctx.module,
            function=fn,
            owner=fn.body,
            target=function_target,
            topologies=ctx.topologies,
            memo=memo,
            bound_vars=set(memo),
            read_only=True,
        )
        self.visit(fn.body, inner)
        return types.callable_type_for_prim_function(fn)


    def value_context(self, stmt, ctx):
        """Discard expression results between statements while retaining visible Vars."""
        return replace(ctx, owner=stmt, parent=ctx, memo=ctx.memo.copy())

    @contextmanager
    def bind(self, var, stmt, ctx):
        key = id(var)
        if key in ctx.bound_vars:
            ctx.error(stmt, f"binding {var.name!r} must use a fresh Var")
        ctx.bound_vars.add(key)
        require_layouts(var, var.type)
        ctx.remember(var, var.type)
        try:
            yield
        finally:
            ctx.forget(var)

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
        type_ = self.visit_expr(value, self.value_context(stmt, ctx))
        if isinstance(value, expr.Var) and isinstance(type_, types.TensorType) and type_.storage is not expr.StorageKind.UMAT:
            ctx.error(stmt, f"{stmt.var.name!r} cannot alias a stored tensor Var {value.name!r}")
        if canonical(stmt.var.type) != type_:
            ctx.error(stmt, f"binding {stmt.var.name!r}: var.type {stmt.var.type} != value.type {type_}")

    def scalar(self, value, ctx, what, *dtypes):
        type_ = self.visit_expr(value, ctx)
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
            facts = ctx.function.target.get_facts(tilefoundry_target.TopologyFacts)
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
            require_variable(arg, self.visit_expr(arg, inner), inner)
        if isinstance(op, core.FunctionRef):
            self.visit_invocation(stmt, inner)
        elif rule is not None:
            if rule(stmt, inner).type != types.TupleType.Void:
                inner.error(stmt, "a statement invocation must return Void")
        elif isinstance(op, expr.Op):
            self.visit_expr(expr.Call(op, stmt.args, type=types.TupleType.Void), inner)
        else:
            inner.error(stmt, f"non-IR node {type(op).__name__}")

    def visit_invocation(self, stmt, ctx):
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
                self.visit_expr(value, inner)
        rule(stmt, inner)


    @typing.override
    def default_visit_leaf(self, node: expr.Expr, operands, ctx: TypeInferContext) -> types.Type:
        ctx.error(node, f"no typeinfer rule for Expr subclass {type(node).__name__}")


def match_signature(stmt, args, params, label, ctx, *, kind="arg"):
    """Compare invocation arguments to the parameters the callee exposes."""
    if len(args) != len(params):
        ctx.error(stmt, f"{label}: {kind} count {len(args)} != param count {len(params)}")
    for index, (arg, param) in enumerate(zip(args, params, strict=True)):
        arg_type = ctx.type_of(arg)
        if canonical(arg_type) != canonical(param.type):
            ctx.error(stmt, f"{label}: {kind}[{index}] type {arg_type} != param {param.name!r} type {param.type}")


def infer_function(fn: core.Function, ctx: TypeInferContext) -> core.Function:
    """Refresh a standalone function's values and inferred result signature."""
    TypeInferVisitor(ranges=True).visit(fn, ctx)
    fn.restamp_return(fn.body.type if fn.body is not None else fn.return_type)
    return fn


def inference_type(
    node: expr.Expr,
    ctx: TypeInferContext | None = None,
    *,
    ranges: bool = False,
) -> types.Type:
    """Infer *expr*; ``ranges=True`` refreshes value ranges but not stored types."""
    return TypeInferVisitor(owns_body=False, ranges=ranges).visit(
        node, ctx if ctx is not None else TypeInferContext()
    )


def infer_prim_function(fn: core.PrimFunction, ctx: valuation.Context | None = None) -> None:
    """Infer the primitive function and its variants."""
    ctx = TypeInferContext() if ctx is None else ctx
    TypeInferVisitor(owns_body=False).visit(fn, ctx)


__all__ = ["TypeInferVisitor", "infer_function", "infer_prim_function", "inference_type", "loop_range", "match_signature"]
