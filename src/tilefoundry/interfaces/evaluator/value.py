"""Evaluator value model."""

from __future__ import annotations

from dataclasses import dataclass, replace

from tilefoundry import core, utils
from tilefoundry.ir import expr, types


class EvalError(Exception):
    """Raised when a program cannot be evaluated (unsupported op / dtype / shape)."""


class Value:
    """Base of every evaluated value."""


@dataclass(frozen=True)
class TensorValue(Value):
    """One ``ShardTensor``; its type is the tensor's."""

    tensor: core.ShardTensor

    @property
    def type(self) -> types.TensorType:
        return self.tensor.type

    @property
    def data(self) -> utils.torch.Tensor:
        """The one global logical tensor; a local view has none."""
        if not self.tensor.is_global:
            raise EvalError("value is a local view; this op reads only the global view")
        return self.tensor.tensor


@dataclass(frozen=True)
class TupleValue(Value):
    """An aggregate of values projected by ``tuple_get_item``."""

    elements: tuple[Value, ...]

    @property
    def type(self) -> types.TupleType:
        """The element types, which a Function boundary checks a tuple argument against."""
        return types.TupleType(tuple(element.type for element in self.elements))


def to_torch_dtype(dtype: expr.DType) -> utils.torch.dtype:
    try:
        return getattr(utils.torch, core.TORCH_DTYPE[dtype.value_dtype])
    except KeyError:
        raise EvalError(f"evaluator: unsupported dtype {dtype}") from None


from_torch_dtype = core.from_torch_dtype


def tensor_type_of(data: utils.torch.Tensor, *, like: types.TensorType) -> types.TensorType:
    """Describe a concrete tensor using the declaration's non-shape fields."""
    value_dtype = from_torch_dtype(data.dtype)
    dtype = like.dtype if value_dtype == like.dtype.value_dtype else value_dtype
    return replace(like, shape=tuple(data.shape), dtype=dtype)


__all__ = [
    "EvalError",
    "TensorValue",
    "TupleValue",
    "Value",
    "from_torch_dtype",
    "tensor_type_of",
    "to_torch_dtype",
]
