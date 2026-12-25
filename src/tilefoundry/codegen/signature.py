"""Parameter and callable metadata used by the runtime."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tilefoundry import target as tilefoundry_target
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
class UnitIdSignature:
    """The unit id of one topology, told to a program that cannot read it."""

    name: str
    topology: str


@dataclass(frozen=True)
class CallableSignature:
    """Runtime entry metadata: the leading unit ids and tensors, with outputs last."""

    name: str
    params: tuple[TensorSignature, ...] = ()
    output_count: int = 0
    leading: tuple[UnitIdSignature, ...] = ()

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


def callable_signature(
    symbol: str, fn: core.PrimFunction, leading: tuple[UnitIdSignature, ...] = ()
) -> CallableSignature:
    """How C++ calls *symbol*, written for *fn*."""
    return CallableSignature(symbol, tuple(tensor_signature_of(param) for param in fn.params if not isinstance(param.type, types.ObjectType)), fn.output_count, leading)


def mangle(root: core.Module, ref: core.FunctionRef) -> str:
    """Encode identifiers by length and decimal indices with a distinct I tag."""
    path = (root.name, *ref.path, ref.name)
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


def unit_id_params(topologies: tuple[types.Topology, ...], target: tilefoundry_target.Target) -> tuple[UnitIdSignature, ...]:
    """One unit id per topology of *topologies* whose ids *target* states.

    A topology the target states has no register the device can read, so its id
    has to arrive with the call. This is the one place the question is asked,
    so a host entry and the launcher it calls cannot answer it differently.
    """
    stated = {
        topology.name
        for topology in target.get_facts(tilefoundry_target.TopologyFacts).topologies
        if topology.from_target
    }
    return tuple(
        UnitIdSignature(
            name=f"tilefoundry_{topology.name}_unit_id",
            topology=topology.name,
        )
        for topology in topologies
        if topology.name in stated
    )


__all__ = [
    "CallableSignature",
    "TensorSignature",
    "UnitIdSignature",
    "callable_signature",
    "export_name",
    "mangle",
    "tensor_signature_of",
    "unit_id_params",
]
