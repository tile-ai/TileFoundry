"""Signature and dispatch constraints of an inferred HIR function."""

from tilefoundry.interfaces import valuation
from tilefoundry.ir import expr, pattern, types


def collect_shape_dims(value, bounds, fn, ctx):
    """Collect size declarations while keeping disagreements visible."""
    if isinstance(value, types.TensorType):
        for entry in value.shape:
            collect_shape_dims(entry, bounds, fn, ctx)
    elif isinstance(value, types.TupleType):
        for field in value.fields:
            collect_shape_dims(field, bounds, fn, ctx)
    elif isinstance(value, expr.Call):
        for arg in value.args:
            collect_shape_dims(arg, bounds, fn, ctx)
    elif isinstance(value, expr.DimVar):
        limits = (value.lo, value.hi)
        prior = bounds.setdefault(value.name, limits)
        if prior != limits:
            ctx.error(
                fn,
                f"inconsistent DimVar bounds for {value.name!r} within "
                f"function signature: [{prior[0]}, {prior[1]}] vs [{value.lo}, {value.hi}]",
            )


def input_dims(fn, ctx):
    inputs = {}
    for param in fn.params:
        collect_shape_dims(param.type, inputs, fn, ctx)
    return inputs


def check_return_dims(fn, return_type, inputs, ctx):
    """Check the result's size declarations against the inputs."""
    collect_shape_dims(return_type, inputs.copy(), fn, ctx)


def check_signature_dims(fn, ctx):
    """Check consistency and specialization bounds; return the input envelope.

    An instantiated implementation retains its range as provenance. Its bound
    dimension can have disappeared from the current signature.
    """
    inputs = input_dims(fn, ctx)
    check_return_dims(fn, fn.return_type, inputs, ctx)
    origin = valuation.origin_of(fn)
    bound = dict(valuation.bound_dims_of(fn) or ())
    declared = input_dims(origin, ctx) if origin is not None and bound and fn.specializations else {}
    for pat in fn.specializations:
        if not isinstance(pat, pattern.Range):
            continue
        envelope = inputs.get(pat.dim_var)
        if envelope is None and pat.dim_var in bound:
            envelope = declared.get(pat.dim_var)
        if envelope is None:
            ctx.error(
                fn,
                f"specialization pattern.Range({pat.dim_var!r}, {pat.lo}, "
                f"{pat.hi}) references unknown DimVar (specializations must "
                "anchor to a DimVar reachable from an input parameter)",
            )
        lo, hi = envelope
        if not (lo <= pat.lo and pat.hi <= hi):
            ctx.error(
                fn,
                f"pattern.Range ({pat.dim_var!r}, {pat.lo}, {pat.hi}) is not "
                f"contained in DimVar envelope [{lo}, {hi}]",
            )
    return inputs


def check_variant(base, variant, signatures, ctx):
    """Check one variant against its dispatch prototype."""
    if variant.variants:
        ctx.error(variant, "a variant must not carry variants (specialization nesting is one level)")
    if not variant.specializations:
        ctx.error(base, "a variant must carry a specialization pattern")
    if variant.body is None:
        ctx.error(base, "a variant must have a real body, not `pass`")
    if variant.name != base.name:
        ctx.error(base, f"variant name {variant.name!r} does not match base {base.name!r}")
    if tuple(p.annotation for p in variant.params) != tuple(p.annotation for p in base.params) or (
        variant.return_annotation != base.return_annotation
    ):
        ctx.error(base, "variant signature must match the base signature")
    signature = valuation.canonical_specialization_signature(variant.specializations)
    if signature in signatures:
        ctx.error(base, f"duplicate variant canonical signature {signature!r}")
    signatures.add(signature)


def check_partition(base, inputs, ctx):
    """Require the variant ranges to partition one input dimension's envelope."""
    dim_vars, ranges = set(), []
    for variant in base.variants:
        for pat in variant.specializations:
            if not isinstance(pat, pattern.Range):
                ctx.error(base, f"only pattern.Range is supported for dispatch (got {type(pat).__name__})")
            dim_vars.add(pat.dim_var)
            ranges.append((pat.lo, pat.hi))
    if len(dim_vars) != 1:
        ctx.error(base, f"variants must dispatch on a single DimVar, got {sorted(dim_vars)}")
    subject = next(iter(dim_vars))
    if subject not in inputs:
        ctx.error(base, f"dispatch DimVar {subject!r} is not reachable from an input parameter")
    lo, hi = inputs[subject]
    cursor = lo
    for first, last in sorted(ranges):
        if first != cursor:
            ctx.error(
                base,
                f"variant ranges do not partition envelope [{lo}, {hi}] — gap or overlap at "
                f"{first} (expected {cursor})",
            )
        cursor = last + 1
    if cursor != hi + 1:
        ctx.error(base, f"variant ranges cover [{lo}, {cursor - 1}] but the envelope is [{lo}, {hi}]")


__all__ = ["check_partition", "check_return_dims", "check_signature_dims", "check_variant"]
