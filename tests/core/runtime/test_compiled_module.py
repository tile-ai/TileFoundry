"""Compiled entry calls follow the signature's output ABI.

See [runtime §1.1](docs/spec/runtime.md#11-runtimemodulepy).
"""

import pytest
import torch

from tilefoundry import codegen, runtime
from tilefoundry.ir import expr, types

_SPEC = "[runtime §1.1](docs/spec/runtime.md#11-runtimemodulepy)"
_AUTO = _SPEC + ": Auto-alloc uses the first tensor's device."
_PRE = _SPEC + ": Pre-alloc returns the supplied tensors."
_RETURN = _SPEC + ": One output is a tensor; multiple outputs form a tuple."
_OUTPUT = _SPEC + ": Output shape and dtype come from output_params."
_CALL = _SPEC + ": Both call forms invoke the entry with output buffers."


def _compiled(output_count, tmp_path):
    signature = codegen.CallableSignature(
        "sum_and_scale",
        params=(
            codegen.TensorSignature(
                "x",
                types.TensorType((2,), expr.DType.f32, layout=None, storage=expr.StorageKind.GMEM),
            ),
            codegen.TensorSignature(
                "total",
                types.TensorType((1,), expr.DType.f64, layout=None, storage=expr.StorageKind.GMEM),
            ),
            *(
                (
                    codegen.TensorSignature(
                        "scaled",
                        types.TensorType(
                            (2,), expr.DType.i64, layout=None, storage=expr.StorageKind.GMEM
                        ),
                    ),
                )
                if output_count == 2
                else ()
            ),
        ),
        output_count=output_count,
    )

    def entry(x, total, *scaled):
        total.copy_(x.sum().reshape(1))
        if scaled:
            scaled[0].copy_(3 * x)

    return runtime.CompiledModule(signature, entry, tmp_path / "unused.so")


@pytest.mark.parametrize("output_count", [1, 2])
@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("preallocate", [False, True])
def test_compiled_call_allocates_or_uses_declared_outputs(
    output_count, device, preallocate, tmp_path
):
    """[runtime §1.1](docs/spec/runtime.md#11-runtimemodulepy): allocation and returns."""
    compiled = _compiled(output_count, tmp_path)
    x = torch.tensor([2.0, 5.0], device=device)
    inputs = {"x": x}
    args = tuple(inputs[param.name] for param in compiled.type.input_params)
    expected = [((1,), torch.float64), ((2,), torch.int64)][:output_count]
    supplied = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in expected)
    result = compiled(*args, *supplied) if preallocate else compiled(*args)
    if output_count == 1:
        assert isinstance(result, torch.Tensor), _RETURN
        outputs = (result,)
    else:
        assert isinstance(result, tuple) and len(result) == output_count, _RETURN
        outputs = result
    for index, (output, (shape, dtype)) in enumerate(zip(outputs, expected, strict=True)):
        assert tuple(output.shape) == shape, _OUTPUT
        assert output.dtype == dtype, _OUTPUT
        assert output.device == x.device, _AUTO if not preallocate else _PRE
        if preallocate:
            assert output is supplied[index], _PRE
    if device == "cpu":
        torch.testing.assert_close(outputs[0], torch.tensor([7.0], dtype=torch.float64), msg=_CALL)
        if output_count == 2:
            torch.testing.assert_close(outputs[1], torch.tensor([6, 15]), msg=_CALL)


@pytest.mark.parametrize("count", [0, 2, 4])
def test_compiled_call_rejects_other_argument_counts(count, tmp_path):
    """[runtime §1.1](docs/spec/runtime.md#11-runtimemodulepy): other arities raise TypeError."""
    compiled = _compiled(2, tmp_path)
    with pytest.raises(TypeError):
        compiled(*(torch.zeros(2) for _ in range(count)))


def test_compiled_auto_allocation_requires_a_tensor_input(tmp_path):
    """[runtime §1.1](docs/spec/runtime.md#11-runtimemodulepy): no tensor means no device."""
    compiled = _compiled(1, tmp_path)
    with pytest.raises(TypeError):
        compiled(5)
