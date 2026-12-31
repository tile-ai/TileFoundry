"""Parameter and callable metadata used by the runtime."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tilefoundry.ir import core, types


@dataclass(frozen=True)
class TensorSignature:
    """A tensor parameter of a runtime entry.

    Dtype, shape, storage and layout are reached through ``type`` rather than
    restated here.
    """

    name: str
    type: types.TensorType


@dataclass(frozen=True)
class CallableSignature:
    """Runtime entry metadata: the tensors, with outputs last."""

    name: str
    params: tuple[TensorSignature, ...] = ()
    output_count: int = 0

    @property
    def input_count(self) -> int:
        return len(self.params) - self.output_count

    @property
    def input_params(self) -> tuple[TensorSignature, ...]:
        return self.params[: self.input_count]

    @property
    def output_params(self) -> tuple[TensorSignature, ...]:
        return self.params[self.input_count :]


def tensor_signature_of(var) -> TensorSignature:
    """The runtime metadata for one declared parameter ``Var``."""
    ty = var.type
    assert isinstance(ty, types.TensorType), (
        f"param {var.name!r} must be TensorType, got {type(ty).__name__}"
    )
    return TensorSignature(name=var.name, type=ty)


def callable_signature(symbol: str, fn: core.PrimFunction) -> CallableSignature:
    """How C++ calls *symbol*, written for *fn*."""
    return CallableSignature(symbol, tuple(tensor_signature_of(param) for param in fn.params if not isinstance(param.type, types.ObjectType)), fn.output_count)


def mangle(root: core.Module, path: tuple[str | int, ...]) -> str:
    """The C++ name of the Module or function at *path* below *root*.

    It encodes identifiers by length and decimal indices with a distinct I tag.
    """
    path = (root.name, *path)
    for segment in path:
        if isinstance(segment, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", segment) is None:
            raise ValueError(f"codegen: invalid path segment {segment!r} in {'.'.join(map(str, path))!r}")
    return "tilefoundry_" + "".join(
        f"I{len(str(segment))}_{segment}" if isinstance(segment, int) else f"{len(segment)}{segment}"
        for segment in path
    )


def export_name(root: core.Module, ref: core.FunctionRef, fn: core.PrimFunction) -> str:
    """The name callers find *fn* by; a synthesized host entry uses that of its callee."""
    path = ref.qualified_name if fn.display_name in (None, fn.name) else fn.display_name
    return f"{root.name}.{path}"


__all__ = [
    "CallableSignature",
    "TensorSignature",
    "callable_signature",
    "export_name",
    "mangle",
    "tensor_signature_of",
]
