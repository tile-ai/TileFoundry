"""The TIR builder refuses induction variables escaping a loop region."""

import pytest

from tilefoundry.ir import dim, expr, types
from tilefoundry.passes import transforms


def test_loop_induction_cannot_escape_the_builder_region():
    builder = transforms.TirBuilder([transforms.TirScope()])
    induction = expr.Var("k", type=types.TensorType.from_umat_scalar())
    bounds = (induction, dim.i64_const(0), dim.i64_const(4), dim.i64_const(1))
    with pytest.raises(transforms.LoweringError, match="value 'k' escapes region mesh"):
        with builder.region(loop=bounds) as region:
            region.result = induction
