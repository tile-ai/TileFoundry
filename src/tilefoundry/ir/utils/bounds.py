"""Concrete upper bounds of dimensions across the dispatch envelope."""

from __future__ import annotations

from math import prod

from tilefoundry.ir import expr, types

__all__ = ["register_strides", "shape_numel_upper_bound", "shape_upper_bound", "upper_bound"]


def upper_bound(dim) -> int:
    """Return a concrete int upper-bound element count for ``dim``."""
    if isinstance(dim, expr.DimVar):
        return int(dim.hi)
    static = expr.static_dim_value(dim)
    if static is not None:
        return static
    return int(dim)


def shape_numel_upper_bound(shape) -> int:
    """Product of per-dim upper bounds.

    The static element count a buffer or layout must hold across every runtime
    shape in the dispatch envelope.
    """
    n = 1
    for s in shape:
        n *= upper_bound(s)
    return n


def shape_upper_bound(shape) -> tuple[int, ...]:
    """Map ``upper_bound`` over every entry of *shape*."""
    return tuple(upper_bound(s) for s in shape)


def register_strides(sl: types.ShardLayout) -> tuple[int, ...]:
    """Project stated strides onto a per-unit register engine.

    Split and extent-1 axes step zero. Divide every other stride by the
    extents of faster Split axes with nonzero stated strides.
    """
    split_axes = {int(a.axis) for a in sl.attrs if isinstance(a, types.Split)}
    physical = types.flatten(types.plain_layout(sl.layout))
    shape, strides = map(shape_upper_bound, (physical.shape, physical.strides))
    split_modes = tuple((strides[axis], shape[axis]) for axis in split_axes if strides[axis] != 0)
    steps = []
    for axis, (extent, stride) in enumerate(zip(shape, strides, strict=True)):
        if axis in split_axes or extent == 1:
            steps.append(0)
            continue
        divisor = prod(width for step, width in split_modes if step < stride)
        if divisor == 0 or stride % divisor:
            raise ValueError(f"register axis {axis}: stride {stride} is not divisible by {divisor}")
        steps.append(stride // divisor)
    return tuple(steps)
