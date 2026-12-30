"""Verify HIR and TIR functions, bindings, calls, and the call scope of each call.

The checked rule set is defined by
[tir §1.3](docs/spec/tir.md#13-primfunction).
"""

from __future__ import annotations

from tilefoundry.interfaces import typeinfer, valuation
from tilefoundry.ir import core, expr, pattern, tir, types


def verify_value_layouts(value: expr.Expr) -> None:
    """Require layouts on stored types during whole-program verification."""
    for node in (value, *core.collect_exprs(value)):
        bound = node.params if isinstance(node, (core.LoopRegion, core.MeshRegion)) else ()
        if isinstance(node, core.LoopRegion):
            bound = (*bound, node.induction_var)
        for held in (node, *bound):
            typeinfer.layouts.require_layouts(held, held.type)


def verify_function(fn: core.Function, *, module=None) -> None:
    """Verify HIR parameters, symbolic dimensions, body, and variants."""
    for p in fn.params:
        if not isinstance(p, expr.Var):
            raise expr.VerifyError(f"hir Function {fn.name!r}: params must be Vars")
    verify_signature_dim_vars(fn)
    if fn.variants:
        if fn.body is not None:
            raise expr.VerifyError(
                f"hir Function {fn.name!r}: a function with variants must have "
                f"no body (a dispatch prototype's body is None / `pass`)"
            )
        verify_variants(fn, module=module)
        return
    if fn.body is None:
        return
    if not isinstance(fn.body, expr.Expr):
        raise expr.VerifyError(
            f"hir Function {fn.name!r}: body must be an Expr or None, got {type(fn.body).__name__}"
        )
    reject_stmt_nodes(fn.body)
    for value in (*fn.params, fn.body):
        verify_value_layouts(value)


def verify_variants(base: core.Function, *, module=None) -> None:
    """Verify a dispatch prototype's variants and their envelope partition."""
    base_param_types = tuple(p.annotation for p in base.params)
    sigs: dict[str, core.Function] = {}
    for v in base.variants:
        if v.variants:
            raise expr.VerifyError(
                f"hir Function {v.name!r}: a variant must not carry variants "
                f"(specialization nesting is one level)"
            )
        if not v.specializations:
            raise expr.VerifyError(
                f"hir Function {base.name!r}: a variant must carry a specialization pattern"
            )
        if v.body is None:
            raise expr.VerifyError(
                f"hir Function {base.name!r}: a variant must have a real body, not `pass`"
            )
        if v.name != base.name:
            raise expr.VerifyError(f"variant name {v.name!r} does not match base {base.name!r}")
        if tuple(p.annotation for p in v.params) != base_param_types or (
            v.return_annotation != base.return_annotation
        ):
            raise expr.VerifyError(
                f"hir Function {base.name!r}: variant signature must match the base signature"
            )
        sig = valuation.canonical_specialization_signature(v.specializations)
        if sig in sigs:
            raise expr.VerifyError(
                f"hir Function {base.name!r}: duplicate variant canonical signature {sig!r}"
            )
        sigs[sig] = v
        verify_function(v, module=module)
    verify_partition(base)


def verify_partition(base: core.Function) -> None:
    """Verify partition.

    Check the variants' ranges partition the base DimVar envelope —
    pairwise disjoint and jointly complete over closed specialization ranges.
    """
    dim_vars: set[str] = set()
    ranges: list[tuple[int, int]] = []
    for v in base.variants:
        for pat in v.specializations:
            if not isinstance(pat, pattern.Range):
                raise expr.VerifyError(
                    f"hir Function {base.name!r}: only pattern.Range is "
                    f"supported for dispatch (got {type(pat).__name__})"
                )
            dim_vars.add(pat.dim_var)
            ranges.append((pat.lo, pat.hi))
    if len(dim_vars) != 1:
        raise expr.VerifyError(
            f"hir Function {base.name!r}: variants must dispatch on a single "
            f"DimVar, got {sorted(dim_vars)}"
        )
    envelope = collect_param_dim_vars(base).get(next(iter(dim_vars)))
    if envelope is None:
        raise expr.VerifyError(
            f"hir Function {base.name!r}: dispatch DimVar "
            f"{next(iter(dim_vars))!r} is not reachable from an input parameter"
        )
    lo, hi = envelope

    cursor = lo
    for rlo, rhi in sorted(ranges):
        if rlo != cursor:
            raise expr.VerifyError(
                f"hir Function {base.name!r}: variant ranges do not partition "
                f"envelope [{lo}, {hi}] — gap or overlap at {rlo} (expected "
                f"{cursor})"
            )
        cursor = rhi + 1
    if cursor != hi + 1:
        raise expr.VerifyError(
            f"hir Function {base.name!r}: variant ranges cover "
            f"[{lo}, {cursor - 1}] but the envelope is [{lo}, {hi}]"
        )


def ingest_dim_vars(ty: object, bounds: dict[str, tuple[int, int]]) -> None:
    """Collect consistent ``DimVar`` bounds recursively from a signature type.

    Tensor tuples and dimension-expression calls are traversed. Reusing a name
    with different bounds raises ``VerifyError``.

    See [types §4](docs/spec/types.md#4-dim--symbolic-shape-dimensions).
    """
    if isinstance(ty, types.TensorType):
        for entry in ty.shape:
            ingest_shape_entry(entry, bounds)
    elif isinstance(ty, types.TupleType):
        for field in ty.fields:
            ingest_dim_vars(field, bounds)


class SignatureDimVisitor(core.ExprVisitor[None]):
    def __init__(self, bounds: dict[str, tuple[int, int]]) -> None:
        super().__init__()
        self.bounds = bounds

    def visit_DimVar(self, entry: expr.DimVar, ctx=None) -> None:
        prior = self.bounds.get(entry.name)
        if prior is None:
            self.bounds[entry.name] = (entry.lo, entry.hi)
        elif prior != (entry.lo, entry.hi):
            raise expr.VerifyError(
                f"inconsistent DimVar bounds for {entry.name!r} within "
                f"function signature: [{prior[0]}, {prior[1]}] vs "
                f"[{entry.lo}, {entry.hi}]"
            )

    def visit_Call(self, entry: expr.Call, ctx=None) -> None:
        for arg in entry.args:
            self.visit(arg, ctx)

    def default_visit(self, entry, ctx=None) -> None:
        return None


def ingest_shape_entry(entry: object, bounds: dict[str, tuple[int, int]]) -> None:
    if isinstance(entry, (expr.DimVar, expr.Call)):
        SignatureDimVisitor(bounds).visit(entry)


def collect_param_dim_vars(fn: core.Function) -> dict[str, tuple[int, int]]:
    """Bounds from ``fn.params`` only.

    Drives envelope ⊆ and unknown-name checks: specializations must
    anchor to a ``DimVar`` reachable from an *input* param, because
    Dispatch subjects lower to ``ShapeOf(param, axis)`` and
    can only reference a value the caller provides.
    """
    bounds: dict[str, tuple[int, int]] = {}
    for p in fn.params:
        ingest_dim_vars(p.type, bounds)
    return bounds


def verify_signature_dim_var_consistency(fn: core.Function) -> None:
    """Scan params + return_type for same-name ``DimVar`` consistency.

    Recurses through ``TensorType`` and ``TupleType``. Raises on any
    same-name disagreement anywhere in the signature.
    """
    bounds: dict[str, tuple[int, int]] = {}
    for p in fn.params:
        ingest_dim_vars(p.type, bounds)
    ingest_dim_vars(getattr(fn, "return_type", None), bounds)


def verify_signature_dim_vars(fn: core.Function) -> None:

    verify_signature_dim_var_consistency(fn)
    param_bounds = collect_param_dim_vars(fn)
    for pat in fn.specializations:
        if not isinstance(pat, pattern.Range):
            continue
        dv_bounds = param_bounds.get(pat.dim_var)
        if dv_bounds is None:
            raise expr.VerifyError(
                f"specialization pattern.Range({pat.dim_var!r}, {pat.lo}, "
                f"{pat.hi}) references unknown DimVar (specializations must "
                f"anchor to a DimVar reachable from an input parameter)"
            )
        lo, hi = dv_bounds
        if not (lo <= pat.lo and pat.hi <= hi):
            raise expr.VerifyError(
                f"pattern.Range ({pat.dim_var!r}, {pat.lo}, {pat.hi}) is not "
                f"contained in DimVar envelope [{lo}, {hi}]"
            )


class StmtRejectingVisitor(core.ExprVisitor[None]):
    def walk_region(self, node: core.LoopRegion | core.MeshRegion, ctx=None) -> None:
        valuation.verify_region_isolated(node)
        for operand in core.expr_children(node):
            self.visit(operand, ctx)

    visit_LoopRegion = walk_region
    visit_MeshRegion = walk_region

    def visit_Call(self, node: expr.Call, ctx=None) -> None:
        for arg in node.args:
            if isinstance(arg, core.Stmt):
                raise expr.VerifyError(
                    f"hir body contains a Stmt node {type(arg).__name__}; hir is expr-only"
                )
            self.visit(arg, ctx)

    def default_visit(self, node, ctx=None) -> None:
        if isinstance(node, core.Stmt):
            raise expr.VerifyError(
                f"hir body contains a Stmt node {type(node).__name__}; hir is expr-only"
            )


def reject_stmt_nodes(node: expr.Expr) -> None:
    StmtRejectingVisitor().visit(node)


def input_params(op_type: type) -> tuple:
    return tuple(param for param in expr.schema_of(op_type).signature if param.kind == "input")


def verify_prim_function(fn: core.PrimFunction, *, ctx: valuation.Context | None = None) -> None:
    """Per [tir §1.3](docs/spec/tir.md#13-primfunction)'s rule list.

    *ctx* is the Module, target and topologies that declare *fn*; a variant
    is checked in the context of its prototype. With no context, a ``Launch``
    callee is not resolved, and an ``Evaluate(FunctionRef)`` is rejected
    because it requires module context.
    """
    if fn.source_file is not None and (fn.variants or fn.body.body):
        raise expr.VerifyError(
            f"PrimFunction {fn.name!r}: a function with source_file has no statements and no variants"
        )
    for variant in fn.variants:
        if len(variant.specializations) != 1 or not isinstance(
            variant.specializations[0], pattern.Range
        ):
            raise expr.VerifyError(f"PrimFunction {fn.name!r}: each variant must have one pattern.Range")
        pat = variant.specializations[0]
        if pattern.locate_dim_var(fn.params, pat.dim_var) is None:
            raise expr.VerifyError(
                f"PrimFunction {fn.name!r}: specialization subject {pat.dim_var!r} "
                "cannot be derived from parameters"
            )
        verify_prim_function(variant, ctx=ctx)

    typeinfer.infer_prim_function(fn, ctx)


def verify_shape_of(node: core.ShapeOf) -> None:
    if not isinstance(node.param, expr.Var):
        raise expr.VerifyError(f"ShapeOf.param must be a Var, got {type(node.param).__name__}")
    if not isinstance(node.axis, int) or isinstance(node.axis, bool) or node.axis < 0:
        raise expr.VerifyError(f"ShapeOf.axis must be a non-negative int, got {node.axis!r}")
    expected = types.TensorType.from_scalar(dtype=expr.DType.i32, storage=expr.StorageKind.RMEM)
    if node.type != expected:
        raise expr.VerifyError(f"ShapeOf.type must be rank-0 i32 scalar TensorType, got {node.type}")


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
    callable, or as the first operand of a Launch.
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
    """Each TIR callee: the callable of an Evaluate, or the first operand of a Launch."""

    def __init__(self):
        self.refs = []

    def generic_visit(self, stmt, ctx=None):
        """Enter control flow only; a custom leaf, such as an intrinsic, names no callee."""
        if isinstance(stmt, (core.Sequential, core.For, core.While, core.If, core.MeshScope)):
            super().generic_visit(stmt, ctx)

    def visit_Evaluate(self, stmt, ctx=None):
        if isinstance(stmt.callable, core.FunctionRef):
            self.refs.append(stmt.callable)
        elif isinstance(stmt.callable, tir.launch.Launch):
            self.refs.append(stmt.args[0])


def verify_module(fns) -> None:
    """Verify a Module tree or a legacy flat function iterable.

    Names are unique within each Module. Variants live on their prototype's
    `variants` field, not as separate same-name entries. A top-level entry is
    never an HIR variant and remains callable when it has no body.
    See [hir §1.1](docs/spec/hir.md#11-function).
    """
    root = fns
    if not isinstance(fns, core.Module):
        root = core.Module("<functions>", ())
        root.replace_functions(fns)
    contexts = valuation.collect_functions(root)
    owners = {id(root): root, **{id(ctx.module): ctx.module for ctx in contexts.values()}}
    groups = tuple(node.functions for node in owners.values())
    for ctx in contexts.values():
        f = ctx.function
        if isinstance(f, core.Function):
            verify_function(f)
            if f.specializations:
                raise expr.VerifyError(
                    f"verify_module: {f.name!r} is a specialization variant at "
                    f"top level; variants live on the base function's "
                    f"`variants`, not as Module.functions entries"
                )
            if f.body is None and not f.variants:
                raise expr.VerifyError(
                    f"verify_module: {f.name!r} has no body and no variants; a "
                    f"module function must be callable"
                )
        elif isinstance(f, core.PrimFunction):
            verify_prim_function(f, ctx=ctx)
        else:
            raise expr.VerifyError(f"verify_module: unknown function type {type(f).__name__}")

    for functions in groups:
        by_name: dict[str, list] = {}
        for f in functions:
            by_name.setdefault(f.name, []).append(f)
        for name, group in by_name.items():
            if len(group) > 1:
                raise expr.VerifyError(
                    f"verify_module: {name!r} appears {len(group)} times; one name "
                    f"maps to one local function (specialization variants live on "
                    f"Function.variants)"
                )


__all__ = [
    "input_params",
    "reached_contexts",
    "verify_function",
    "verify_module",
    "verify_prim_function",
    "verify_shape_of",
    "verify_value_layouts",
]
