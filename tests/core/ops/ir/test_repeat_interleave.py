"""A dynamic access relation must keep the runtime extent's original binding."""

from tests.core.ops.ir._support import make_call
from tilefoundry import services
from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import tensor


def test_a_runtime_extent_repeats_to_twice_that_value():
    """``x[0:rows]`` stores its extent as the runtime ``rows`` alone.

    Repeating it gives ``2 * rows`` over that same ``rows``, in the type and as the extent of the
    space the Op walks.
    """
    rows = expr.Var(type=types.TensorType.from_scalar(expr.DType.i64), name="rows")
    source = types.TensorType((rows, 4), expr.DType.f32, types.Layout((rows, 4), (4, 1)), "gmem")
    call = make_call(tensor.RepeatInterleave(repeats=2, axis=0), (source,))
    ctx = typeinfer.TypeInferContext()
    grown = typeinfer.TypeInferVisitor().visit(call, ctx).shape[0]
    walked = [
        value for relation in access.relations_of(call, ctx) for value in relation.values.values()
    ]

    assert len(walked) == 2
    for extent in (grown, *walked):
        assert services.normalize_dim(extent) == services.normalize_dim(
            services.simplify_dim("mul", (2, rows))
        )
        assert [arg is rows for arg in extent.args if isinstance(arg, expr.Var)] == [True]
