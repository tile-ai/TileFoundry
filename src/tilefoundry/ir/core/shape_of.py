"""``tir.ShapeOf`` — runtime shape value of a parameter's tensor at a given axis.

The expression's ``type`` is rank-0 ``TensorType`` of dtype ``i32`` in ``rmem`` -- a
scalar, the type ``verify_shape_of`` requires. An axis a tensor's type leaves open
travels with its pointer, so the extent this reads is already a parameter of the call;
nothing derives one from a name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tilefoundry import services
from tilefoundry.ir import expr, types


@dataclass(unsafe_hash=True)
class ShapeOf(expr.DimensionOperators, expr.Expr):
    """Runtime shape value of a parameter's tensor at a given axis.

    It carries the range of the extent its parameter's type states at that axis, so
    ``dim_range`` bounds it as that extent. It has the operators of ``DimensionOperators``,
    so arithmetic on it builds a dimension-operator ``Call``, as a launch extent such as
    ``shape_of(x, axis=0) + 1`` reads. It is not a value ``is_dimension`` accepts.
    """

    type: types.TensorType = field(
        default_factory=lambda: types.TensorType.from_scalar(
            expr.DType.i32, storage=expr.StorageKind.RMEM
        ),
        kw_only=True,
    )
    param: expr.Var
    axis: int

    def __post_init__(self) -> None:
        """Check the metadata, then record the range of the stated extent where it has one."""
        super().__post_init__()
        shape = getattr(self.param.type, "shape", None)
        if not isinstance(shape, tuple) or not 0 <= self.axis < len(shape):
            return
        try:
            bounds = services.dim_range(shape[self.axis])
        except NotImplementedError:
            return
        if bounds is not None:
            self.attach_metadata(expr.RangeMetadata(*bounds))


def shape_of(param: expr.Var, *, axis: int) -> ShapeOf:
    """Author the same runtime extent expression that the TIR printer emits."""
    return ShapeOf(param=param, axis=axis)


__all__ = ["ShapeOf", "shape_of"]
