"""Concrete upper bounds of dimensions across the dispatch envelope."""

from __future__ import annotations

from math import prod

from tilefoundry import services
from tilefoundry.ir import types

__all__ = ["register_strides", "shape_numel_upper_bound", "shape_upper_bound", "upper_bound"]


def upper_bound(dim) -> int:
    """Return a concrete int upper-bound element count for ``dim``."""
    bounds = services.dim_range(dim)
    if bounds is None:
        raise ValueError(f"dimension {dim!r} has no upper bound")
    return bounds[1] - 1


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
    local = types.shard_layout_local_shape(sl, require_static=False)
    for axis in sorted(split_axes):
        if strides[axis] != 0 and upper_bound(local[axis]) > 1:
            raise ValueError(
                f"register axis {axis}: each unit holds {local[axis]!r} elements of this "
                "split axis in one register; split the axis into two layout modes"
            )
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
