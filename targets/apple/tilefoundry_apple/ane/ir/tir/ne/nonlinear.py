"""What a neural-engine task applies to its result."""

import struct
from enum import Enum
from functools import partial
from types import MappingProxyType

from tilefoundry import utils
from tilefoundry.ir import expr
from tilefoundry_apple.ane.ir.tir import evaluation

SAMPLES = 33
SIGNIFICANT_BITS = 11
CENTRED = 1
ODD = 0x60
ORIGINS = MappingProxyType({CENTRED: 16, ODD: 0})


@expr.register_type(dialect="T", namespace="ane")
class Nonlinear(Enum):
    """What a neural-engine task applies after its arithmetic."""

    NONE = "none"
    RELU = "relu"
    SIGMOID = "sigmoid"
    SILU = "silu"
    GELU = "gelu"
    TANH = "tanh"


TABLES = MappingProxyType(
    {
        Nonlinear.SIGMOID: bytes.fromhex(
            "f8c829480000003c7f0d87107713261610192b1cda1ea0219b248127122adb2c"
            "a12fd6314e340a360038fb38d9398a3a0c3b653b9f3bc43bdb3be93bf23bf83b"
            "fb3bfd3bfe3bff3bff3bac090c173e16e63b0100010000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
        ),
        Nonlinear.SILU: bytes.fromhex(
            "1ac9007c0000007ccd985e9c659eefa07ba3a9a53ba845aa8eac85ae88b010b2"
            "a9b370b460b484b2fb96be34d039e43c0b3f9f40b741cc42dc437344f8447a45"
            "fc457e46fe467f47ff475d9491a1003c009c0100010000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
        ),
        Nonlinear.GELU: bytes.fromhex(
            "66c4007c0000007c00008a8e30925797f09b11a0bfa3eca6bfa975ac67ae3db0"
            "1eb184b104b1cfae2d9298307e359f38b83a783c9a3db93ed23f7240f8407c41"
            "fe417f4200438043004400000000003c00000200010000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
        ),
        Nonlinear.TANH: bytes.fromhex(
            "000000440000003c0000f52fd633bc35653770381539a239183a793ac93a0a3b"
            "3e3b673b883ba23bb63bc63bd33bdd3be53beb3bef3bf33bf63bf83bfa3bfb3b"
            "fc3bfd3bfe3bfe3bff3b000000000000003c0300600000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
        ),
    }
)


def significant(value):
    """Round to fp16's 11 significant bits, a tie away from zero, at any binary exponent."""
    torch = utils.torch
    mantissa, exponent = torch.frexp(value)
    scaled = mantissa * 2**SIGNIFICANT_BITS
    rounded = torch.copysign(torch.floor(scaled.abs() + 0.5), scaled)
    return torch.ldexp(rounded, (exponent - SIGNIFICANT_BITS).to(value.dtype))


def lookup(table: bytes, x):
    """Evaluate a lookup table at x as the engine does.

    The 64 halfwords hold fp16 ``x_lo``, ``x_hi``, the outputs at or beyond them, 33 samples,
    the left and right lines, the shift and the mode. Sample i sits at ``a * 2**shift +
    origin``: ``a = x`` and origin 16 in centred mode 1, ``a = |x|``, origin 0 and the sign of x
    in odd mode 0x60. Between samples ``f16(A + significant(f16(B - A) * g))`` steps from the
    sample A nearer the origin; beyond them a line gives ``f16(f16(slope * a) + offset)``.
    """
    torch = utils.torch
    halves = torch.frombuffer(bytearray(table), dtype=torch.float16).double()
    low, high, below, above = halves[:4]
    samples = halves[4 : 4 + SAMPLES]
    left, left_offset, right, right_offset = halves[4 + SAMPLES : 8 + SAMPLES]
    shift, mode = struct.unpack_from("<2H", table, 2 * (8 + SAMPLES))
    if mode not in ORIGINS:
        raise ValueError(f"lookup-table mode {mode:#x} is not decoded yet")
    x = x.double()
    a = x.abs() if mode == ODD else x
    origin = ORIGINS[mode]
    position = a * 2**shift + origin
    steps = a.abs() * 2**shift
    whole = steps.floor()
    toward = torch.where(a < 0, -1.0, 1.0)
    near, far = (
        (origin + toward * index).clamp(0, SAMPLES - 1).nan_to_num().long()
        for index in (whole, whole + 1)
    )
    start = samples[near]
    step = evaluation.f16(samples[far] - start)
    y = evaluation.f16(start + significant(step * (steps - whole)))
    y = torch.where(position <= 0, evaluation.f16(evaluation.f16(left * a) + left_offset), y)
    y = torch.where(
        position > SAMPLES - 1, evaluation.f16(evaluation.f16(right * a) + right_offset), y
    )
    y = torch.where(a <= low, below, y)
    y = torch.where(a >= high, above, y)
    return torch.copysign(y, x) if mode == ODD else y


KINDS = MappingProxyType(
    {
        Nonlinear.NONE: lambda value: value,
        Nonlinear.RELU: lambda value: value.relu(),
        **{kind: partial(lookup, table) for kind, table in TABLES.items()},
    }
)


def apply(kind: Nonlinear, x):
    """x, max(x, 0), or the kind's lookup table at x."""
    return KINDS[kind](x)


__all__ = ["Nonlinear", "TABLES", "apply", "lookup"]
