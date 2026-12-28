"""Address equivalence for directly constructed nested storage layouts."""

import pytest

from tilefoundry.ir import core, dim, expr, types
from tilefoundry.passes import transforms


@pytest.mark.parametrize(
    "outer, offset, addresses",
    (
        (types.Layout((1, 8)), 0, range(0, 8)),
        (types.Layout((1, 8)), 8, range(8, 16)),
        (types.Layout((1, 8), (0, 2)), 0, range(0, 16, 2)),
    ),
    ids=("offset_0", "offset_8", "outer_stride_2"),
)
def test_a_view_keeps_the_addresses_of_a_composed_inner_layout(outer, offset, addresses):
    """The inner reads ``offset + outer(c)``, which can reach a coordinate of its unit mode."""
    composed = types.ComposedLayout(types.Layout((1, 8), (8, 1)), offset, outer)
    desired = types.TensorType((1, 8), expr.DType.f32, composed, expr.StorageKind.SMEM)
    source = expr.Var("source", type=desired)
    function = core.Function.from_parts(name="row", params=(source,), body=source, return_type=desired)
    view = transforms.StoragePlan(function).view(0, None, desired)
    assert view.target.layout == view.type.layout
    assert [view.type.layout((0, j)) for j in range(8)] == list(addresses)


def test_loop_induction_cannot_escape_the_builder_region():
    builder = transforms.TirBuilder([transforms.TirScope()])
    induction = expr.Var("k", type=types.TensorType.from_umat_scalar())
    bounds = (induction, dim.i64_const(0), dim.i64_const(4), dim.i64_const(1))
    with pytest.raises(transforms.LoweringError, match="value 'k' escapes region mesh"):
        with builder.region(loop=bounds) as region:
            region.result = induction
