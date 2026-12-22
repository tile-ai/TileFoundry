"""Declared tensor transfers fail explicitly without their runtime support."""

import pytest

from tilefoundry.ir import core
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen
from tilefoundry_nvidia.cuda.ir.tir import memory


@pytest.mark.parametrize(
    "op",
    (
        memory.StMatrix(),
        memory.CopyReduceAsyncTensor(),
    ),
)
def test_declared_transfer_requires_runtime_support(op):
    context = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(RuntimeError, match=rf"no codegen handler for {type(op).__name__} on cuda\.Target"):
        context.visit(core.Evaluate(op, ()))
