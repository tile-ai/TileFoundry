"""Direct statement emission refuses unresolved instance/function references."""

import pytest

from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen


@pytest.mark.parametrize(
    "ref,indexed",
    [
        (core.FunctionRef(("mm",), None), False),
        (core.FunctionRef(("layers", None), None), True),
        (core.FunctionRef(("layers", 0), None), False),
        (core.FunctionRef((), "add"), False),
    ],
)
def test_direct_reference_statement_requires_a_codegen_handler(ref, indexed):
    tensor = types.TensorType((4,), expr.DType.f32, types.Layout((4,), (1,)), expr.StorageKind.GMEM)
    x, y = (expr.Var(name=name, type=tensor) for name in ("x", "y"))
    index = expr.Constant(type=types.TensorType.from_scalar(expr.DType.i64), value=0)
    args = (index, x, y) if indexed else (x, y)
    emitter = codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(RuntimeError, match="no codegen handler for Op FunctionRef"):
        emitter.visit(core.Evaluate(ref, args), emitter.context())
