"""Type inference over expressions, functions, and authored regions."""

from __future__ import annotations

import typing
from dataclasses import replace

from tilefoundry import services
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, dim, expr, types, utils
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


def call_function(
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
    inner = replace(callee_ctx, function=callee, owner=callee, parent=None, call_site=None, memo={})
    context = (
        None
        if inner.module is None
        else (id(inner.module), inner.target, inner.topologies)
    )
    key = (id(callee), arg_types, ctx.mesh_scope, context)
    cached = ctx.instantiated_memo.get(key)
    if cached is not None:
        return cached
    result = TypeInferVisitor(memo=memo, owns_body=False, ranges=False).visit(
        callee.body, inner
    )
    ctx.remember_instance(key, result)
    return result


class TypeInferVisitor(valuation.Visitor[types.Type]):
    """Derive one type for each ``Expr`` kind.

    See [hir §1.1](docs/spec/hir.md#11-function) and
    [visitor-registry §4](docs/spec/visitor-registry.md#4-instance-1--typeinfer).

    The context owns one identity memo for the current inference scope. A
    missing leaf raises through ``default_visit_leaf`` rather than trusting a
    stale ``expr.type``.
    """

    def __init__(self, *, memo=None, owns_body: bool = True, ranges: bool = False) -> None:
        super().__init__(memo=memo)
        self.memo_supplied = memo is not None
        self.visit_depth = 0
        self.owns_body = owns_body
        self.ranges = ranges

    def visit(self, node: expr.Expr, ctx: TypeInferContext) -> types.Type:
        """Derive one type while preserving the active execution domain."""
        outermost = self.visit_depth == 0
        if outermost:
            if self.memo_supplied:
                ctx = replace(ctx, memo=self.memo)
            else:
                self.memo = ctx.memo
        cached = id(node) in self.memo
        self.visit_depth += 1
        try:
            results = super().visit(node, ctx)
            if not isinstance(results, TypeInferResults):
                results = TypeInferResults(results)
            result = dim.canonicalize_dims(results.type)
            if (
                not cached
                and isinstance(node, expr.Call)
                and not isinstance(node.target, core.FunctionRef)
                and getattr(node.target, "result_rule", None) != "stated"
            ):
                try:
                    result = unite_varying(node, result, ctx)
                except ValueError as error:
                    ctx.error(node, str(error))
            result = utils.canonical(result)
            require_layouts(node, result)
            if isinstance(node, expr.Call):
                require_axis_groups(node, result, ctx)
            self.memo[id(node)] = (node, result)
            if self.owns_body:
                node.retype(result)
            if self.ranges and not cached:
                record_range(node, results)
            return result
        finally:
            self.visit_depth -= 1

    def visit_operands(self, node: expr.Expr, ctx: TypeInferContext) -> tuple[types.Type, ...]:
        """Infer Expr operands while treating symbolic dimensions as meta-scalars."""
        return tuple(
            types.TensorType.from_umat_scalar() if isinstance(child, expr.DimVar) else self.visit(child, ctx)
            for child in core.expr_children(node)
        )

    def visit_leaf_Var(self, var: expr.Var, operands, ctx: TypeInferContext) -> types.Type:
        return var.type

    def visit_leaf_Constant(self, c: expr.Constant, operands, ctx: TypeInferContext) -> types.Type:
        return c.type

    def visit_leaf_Call(self, call: expr.Call, arg_types, ctx: TypeInferContext) -> types.Type:
        target = call.target
        if isinstance(target, core.FunctionRef):
            try:
                target.check_indices(target.indices(arg_types))
                arg_types = target.arguments(arg_types)
                callee_ctx = ctx.callee_context(call)
                check_input_reachability(callee_ctx.function, arg_types, ctx.mesh_scope, ctx)
            except (KeyError, ValueError) as error:
                ctx.error(call, str(error))
            return call_function(call, arg_types, ctx, callee_ctx)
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
            if self.owns_body:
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
        if self.ranges:
            record_range(
                region.induction_var,
                TypeInferResults(
                    index_type, value_range=loop_range(region.start, region.extent, region.step)
                ),
            )
        inner = TypeInferVisitor(
            memo=memo,
            owns_body=self.owns_body,
            ranges=self.ranges,
        )
        ctx = replace(ctx.enter_region(region), memo=memo)
        body_type = inner.visit(region.body, ctx)
        carried = region.params[: len(region.yield_values)]
        for index, (phi, y) in enumerate(zip(carried, region.yield_values, strict=True)):
            entry_type = memo[id(phi)][1]
            yield_type = inner.visit(y, ctx)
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
            inner.visit(carried[0], ctx)
            if len(carried) == 1
            else types.TupleType(fields=tuple(inner.visit(phi, ctx) for phi in carried))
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
        inner = TypeInferVisitor(
            memo=memo,
            owns_body=self.owns_body,
            ranges=self.ranges,
        )
        try:
            entered = ctx.enter_region(node)
        except ValueError as error:
            ctx.error(node, str(error))
        return inner.visit(node.body, replace(entered, memo=memo))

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
            if self.owns_body:
                param.restamp(param.annotation, param_type)
        if fn.body is not None:
            body_type = TypeInferVisitor(
                memo=memo,
                owns_body=self.owns_body,
                ranges=self.ranges,
            ).visit(fn.body, replace(ctx, memo=memo))
            if self.owns_body and body_type != fn.return_type:
                check_return_dims(fn, body_type, inputs, ctx)
        signatures = set()
        for nested in fn.variants:
            check_variant(fn, nested, signatures, ctx)
            TypeInferVisitor(
                owns_body=self.owns_body,
                ranges=self.ranges,
            ).visit(nested, ctx)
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

    @typing.override
    def default_visit_leaf(self, node: expr.Expr, operands, ctx: TypeInferContext) -> types.Type:
        ctx.error(node, f"no typeinfer rule for Expr subclass {type(node).__name__}")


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


__all__ = ["TypeInferVisitor", "infer_function", "inference_type", "loop_range"]
