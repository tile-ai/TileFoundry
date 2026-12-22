"""Closed failure of missing CUDA operation visitors."""

from __future__ import annotations

import pytest

from tests.core.visitor_registry.test_visitor_registry import (
    _t,
)
from tilefoundry import codegen
from tilefoundry.interfaces import cost
from tilefoundry.ir import core, expr
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen


def test_visitors_fail_closed_when_unregistered() -> None:
    """An Op with no registered handler is an error, never a silent no-op or a zero result.

    An Op with no registered handler is an error, never a silent no-op
    or a zero result — for codegen and Cost Evaluators alike.
    """

    class _UnknownOp(expr.Op):
        pass

    call = expr.Call(type=_t(), target=_UnknownOp(), args=())
    context = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm")).context()
    with pytest.raises(RuntimeError, match="no codegen handler for _UnknownOp"):
        context.expr(call)
    with pytest.raises(expr.VerifyError, match="no cost evaluator registered for _UnknownOp"):
        cost.Visitor().visit_Call(call, cost.Context())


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
        context.expr(expr.Call(EffectOp(), (), type=_t()))
