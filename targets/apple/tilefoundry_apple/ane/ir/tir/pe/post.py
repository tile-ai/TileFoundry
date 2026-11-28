"""The function a planar-engine reduction applies to its result, as the engine computes it."""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from tilefoundry import utils
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import expr
from tilefoundry_apple.ane.ir.tir import evaluation

FRACTION_STEPS = 1024
LINE_UNIT = 32
SMALLEST = 2.0**-30


@expr.register_type(dialect="T", namespace="ane")
class Post(Enum):
    """What the engine applies to a reduction result: identity, 1/x, sqrt(x) or 1/sqrt(x)."""

    NONE = "none"
    INVERSE = "inverse"
    SQRT = "sqrt"
    RSQRT = "rsqrt"


@dataclass(frozen=True)
class Lines:
    """A function of x = m * 2**e (m in [1, 2), e integer) as a line over each segment of m.

    The table spans ``period`` binades: ``e mod period`` picks one, whose ``2**10 / steps``
    segments each take ``steps`` consecutive 10-bit fractions of m. A segment's line gives
    ``floor((start + step * j) / 32 + 1/2)`` units of ``2**-bits`` at its j-th input, and the
    result scales by ``2**(direction * (e - e mod period) / period)``.
    """

    period: int
    steps: int
    bits: int
    direction: int
    zero: float
    odd: bool
    lines: tuple[tuple[int, int], ...]


TABLES = MappingProxyType(
    {
        Post.RSQRT: Lines(2, 64, 11, -1, float("inf"), False, tuple((16 * start, 2 * step) for start, step in (
            (4094, -15), (3973, -14), (3862, -13), (3759, -12), (3663, -11), (3574, -10), (3494, -10), (3416, -9),
            (3342, -8), (3277, -8), (3215, -8), (3152, -7), (3097, -7), (3041, -6), (2991, -6), (2943, -6),
            (2897, -11), (2810, -10), (2730, -9), (2656, -8), (2591, -8), (2527, -7), (2471, -7), (2414, -6),
            (2365, -6), (2318, -6), (2271, -5), (2229, -5), (2190, -5), (2153, -5), (2114, -4), (2080, -4),
        ))),
        Post.SQRT: Lines(2, 32, 10, 1, 0.0, False, (
            (32752, 16), (33264, 16), (33783, 15), (34273, 15), (34756, 15), (35232, 15), (35702, 15), (36182, 14),
            (36640, 14), (37092, 14), (37538, 14), (37980, 14), (38416, 14), (38865, 13), (39292, 13), (39715, 13),
            (40133, 13), (40546, 13), (40956, 13), (41362, 13), (41776, 12), (42176, 12), (42568, 12), (42960, 12),
            (43348, 12), (43732, 12), (44112, 12), (44488, 12), (44864, 12), (45232, 12), (45618, 11), (45983, 11),
            (46348, 22), (47062, 22), (47764, 22), (48473, 21), (49156, 21), (49829, 21), (50493, 21), (51164, 20),
            (51812, 20), (52452, 20), (53084, 20), (53726, 19), (54343, 19), (54954, 19), (55558, 19), (56155, 19),
            (56762, 18), (57346, 18), (57926, 18), (58500, 18), (59068, 18), (59647, 17), (60204, 17), (60757, 17),
            (61304, 17), (61847, 17), (62384, 17), (62918, 17), (63456, 16), (63984, 16), (64496, 16), (65008, 16),
        )),
        Post.INVERSE: Lines(1, 32, 11, -1, float("inf"), True, tuple((8 * start, step) for start, step in (
            (8191, -62), (7942, -58), (7709, -55), (7489, -52), (7281, -49), (7085, -47), (6898, -44), (6721, -42),
            (6553, -40), (6393, -38), (6241, -36), (6097, -35), (5957, -33), (5826, -32), (5700, -31), (5577, -29),
            (5461, -28), (5350, -27), (5243, -26), (5140, -25), (5041, -24), (4946, -23), (4854, -22), (4766, -21),
            (4682, -21), (4599, -20), (4519, -19), (4444, -19), (4369, -18), (4297, -17), (4228, -17), (4160, -16),
        ))),
    }
)


def apply(post: Post, x):
    """The engine's post function of x, whose values carry at most 11 significant bits.

    The result is rounded to 11 significant bits and then to fp16, a tie away from zero.
    0 gives the table's ``zero``, and a negative x gives 0 unless the function is odd. An
    x of magnitude below 2**-30, or infinite, is not decoded yet.
    """
    if post is Post.NONE:
        return evaluation.f16(x)
    torch = utils.torch
    table = TABLES[post]
    magnitude = x.abs()
    if (((magnitude > 0) & (magnitude < SMALLEST)) | magnitude.isinf()).any():
        raise evaluator.EvalError(
            f"T.ane.reduce: {post.name} of a value below 2**-30 or infinite is not decoded yet"
        )
    mantissa, exponent = torch.frexp(magnitude)
    exponent = exponent - 1
    binade = exponent.remainder(table.period)
    fraction = ((mantissa * 2 - 1) * FRACTION_STEPS).round().long()
    segment = binade * (FRACTION_STEPS // table.steps) + fraction // table.steps
    lines = torch.tensor(table.lines, dtype=torch.float64)
    start, step = lines[segment.clamp(0, len(table.lines) - 1)].unbind(-1)
    units = torch.floor((start + step * (fraction % table.steps)) / LINE_UNIT + 0.5)
    power = table.direction * torch.div(exponent - binade, table.period, rounding_mode="floor")
    y = evaluation.f16(evaluation.significant(torch.ldexp(units, (power - table.bits).double())))
    y = torch.where(magnitude == 0, table.zero, y)
    if table.odd:
        return torch.copysign(y, x)
    return torch.where(x < 0, 0.0, y)


__all__ = ["Lines", "Post", "TABLES", "apply"]
