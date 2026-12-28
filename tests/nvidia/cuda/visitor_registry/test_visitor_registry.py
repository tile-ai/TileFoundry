"""The CUDA emitter rejects visitor results with the wrong form."""

import pytest

from tilefoundry import codegen
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen


def test_evaluate_rejects_expression_text(monkeypatch) -> None:
    class ValueOp(expr.Op):
        pass

    key = (cuda.Target, ValueOp)
    monkeypatch.setitem(codegen.registry.entries, key, lambda node, ctx: "42")
    emitter = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(RuntimeError, match="ValueOp .*Evaluate"):
        emitter.visit(core.Evaluate(ValueOp(), ()), emitter.context())


def test_expression_requires_text(monkeypatch) -> None:
    class EffectOp(expr.Op):
        pass

    key = (cuda.Target, EffectOp)
    monkeypatch.setitem(codegen.registry.entries, key, lambda node, ctx: None)
    context = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm")).context()
    with pytest.raises(RuntimeError, match="EffectOp must return expression text"):
        context.expr(expr.Call(EffectOp(), (), type=types.TensorType.from_scalar(expr.DType.f32)))
