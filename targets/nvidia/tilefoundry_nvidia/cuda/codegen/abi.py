"""CUDA parameter-name checks and C++ spellings."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType

from tilefoundry import codegen
from tilefoundry.ir import types, utils

SMEM_BASE_BYTES = 1024
"""The dynamic shared-memory base alignment, covering SM90 swizzle periods."""

OBJECT_CPP = MappingProxyType({"cuda.tensor_map": "CUtensorMap"})

CUDA_CPP: Mapping[str, str] = MappingProxyType({
    "f32": "float",
    "bf16": "__nv_bfloat16",
    "f16": "half",
    "fp8e4m3": "__nv_fp8_e4m3",
    "i32": "int",
    "i64": "long long",
    "bool": "bool",
})


def topology_enumerator(name: str) -> str:
    """Map a topology name to its C++ ``tilefoundry::TopologyLevel`` enumerator.

    Loud on an unknown topology rather than silently defaulting.
    """
    enumerators = {
        "gpu": "tilefoundry::TopologyLevel::gpu",
        "cta": "tilefoundry::TopologyLevel::cta",
        "thread": "tilefoundry::TopologyLevel::thread",
    }
    try:
        return enumerators[name]
    except KeyError:
        raise ValueError(
            f"unknown topology {name!r}; expected one of {sorted(enumerators)}"
        ) from None


def float_literal(value) -> str:
    """A C++ ``float`` spelling of a Python number."""
    value = float(value)
    if math.isfinite(value):
        return f"{value!r}f"
    bits = "7fc00000" if math.isnan(value) else "7f800000" if value > 0 else "ff800000"
    return f"__int_as_float(0x{bits})"


def materialised_layout(layout):
    """The layout a value is written in: the physical projection of a shard layout.

    Every emitter that wraps a value or asks how it was wrapped reads this. A tile
    that varies only per CTA is then plain to the threads of that CTA. See
    [shard §6.1](docs/spec/shard.md#61-shard-attr-semantics).
    """
    return utils.physical_layout(layout) if isinstance(layout, types.ShardLayout) else layout


def dtype_to_cpp(dtype_name: str) -> str:
    t = CUDA_CPP.get(dtype_name)
    if t is None:
        raise ValueError(f"unsupported dtype for CUDA codegen: {dtype_name!r}")
    return t


CPP_KEYWORDS = frozenset(
    """
    alignas alignof and and_eq asm atomic_cancel atomic_commit atomic_noexcept auto
    bitand bitor bool break case catch char char8_t char16_t char32_t class compl
    concept const consteval constexpr constinit const_cast continue co_await
    co_return co_yield decltype default delete do double dynamic_cast else enum
    explicit export extern false float for friend goto if inline int long mutable
    namespace new noexcept not not_eq nullptr operator or or_eq private protected
    public reflexpr register reinterpret_cast requires return short signed sizeof
    static static_assert static_cast struct switch synchronized template this
    thread_local throw true try typedef typeid typename union unsigned using
    virtual void volatile wchar_t while xor xor_eq
""".split()
)


def check_parameter_names(path, params, strides: tuple[str, ...] = ()) -> None:
    """Check parameter and stride spellings and collisions with every generated view name."""
    occupied = {}
    for name, param in (*((stride, None) for stride in strides), *((param.name, param) for param in params)):
        if (
            re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None
            or name in CPP_KEYWORDS
            or name.startswith("tilefoundry_")
        ):
            raise ValueError(f"codegen: invalid parameter {name!r} in {path!r}")
        generated = []
        if param is not None and not isinstance(param.type, types.ObjectType):
            generated = [f"{name}_tensor", *(codegen.extent_name(param, axis) for axis in codegen.dynamic_axes(param))]
        for spelling in (name, *generated):
            if spelling in occupied:
                raise ValueError(
                    f"codegen: parameter {name!r} in {path!r} collides at "
                    f"{spelling!r} with parameter {occupied[spelling]!r}"
                )
            occupied[spelling] = name


__all__ = ["OBJECT_CPP", "SMEM_BASE_BYTES", "check_parameter_names", "dtype_to_cpp", "float_literal", "materialised_layout", "topology_enumerator"]
