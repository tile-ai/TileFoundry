"""Torch evaluation helpers shared by the ANE Ops: every Op writes its dst operand."""

from tilefoundry import utils

SIGNIFICANT_BITS = 11


def f16(value):
    """Round to fp16 with ties away from zero, as each ANE arithmetic step does.

    torch rounds a tie to the even fp16 value; here a value exactly halfway between
    two fp16 values takes the one farther from zero. The result keeps *value*'s dtype.
    """
    torch = utils.torch
    magnitude = value.abs()
    nearest = magnitude.to(torch.float16)
    above = (nearest.view(torch.int16) + 1).view(torch.float16)
    below = nearest.to(magnitude.dtype)
    tie = (below < magnitude) & (magnitude - below == above.to(magnitude.dtype) - magnitude)
    return torch.copysign(torch.where(tie, above, nearest).to(value.dtype), value)


def significant(value):
    """Round to fp16's 11 significant bits, a tie away from zero, at any binary exponent."""
    torch = utils.torch
    mantissa, exponent = torch.frexp(value)
    scaled = mantissa * 2**SIGNIFICANT_BITS
    rounded = torch.copysign(torch.floor(scaled.abs() + 0.5), scaled)
    return torch.ldexp(rounded, (exponent - SIGNIFICANT_BITS).to(value.dtype))


def write(destination, result):
    """Copy *result* into *destination*, narrowing to its dtype, and return it."""
    destination.data.copy_(result.to(destination.data.dtype))
    return destination


__all__ = ["f16", "significant", "write"]
