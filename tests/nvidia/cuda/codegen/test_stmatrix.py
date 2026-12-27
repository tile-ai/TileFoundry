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
    ),
)
def test_declared_transfer_requires_runtime_support(op):
    emitter = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    context = emitter.context()
    with pytest.raises(RuntimeError, match=rf"no codegen handler for {type(op).__name__} on cuda\.Target"):
        emitter.visit(core.Evaluate(op, ()), context)


@pytest.mark.parametrize("op", (memory.CopyAsyncTensor(), memory.CopyReduceAsyncTensor()))
def test_hir_tensor_map_instructions_require_lowering(op):
    emitter = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(NotImplementedError, match=r"T\.cuda\.copy_async_tensor_tx.*T\.cuda\.copy_async_tensor_store"):
        emitter.visit(core.Evaluate(op, ()), emitter.context())
