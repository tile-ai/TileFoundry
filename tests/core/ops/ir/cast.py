# RUN: roundtrip %s:CastFp8e4m3
# RUN: evaluate %s:CastFp8e4m3 %s:Fp8e4m3Reference
# RUN: evaluate %s:CastF8e8m0 %s:F8e8m0Reference
# RUN: tilefoundry analyze %s:TestCastCarriesShardedLayout0 | filecheck %s --check-prefix=LAYOUT0

# LAYOUT0: result =
# LAYOUT0: # Tensor[(16, 8), "bf16", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT0-NEXT: return result

"""At E4M3 spacing 8, the tie at 100 rounds to the even significand of 96.

The exponent-only format preserves powers of two and rounds 3 and 100 up.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class TestCastCarriesShardedLayout0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', ShardLayout(layout=Layout((16, 8), (8, 1)), attrs=(S(0),), mesh=gpu)]):
        result = tf.cast(x0, dtype='bf16')
        return result


@module(entry="run", target=cpu.Target())
class CastFp8e4m3:
    @func
    def run() -> Tensor[(8,), "bf16"]:
        scalar = tf.zeros(Tensor[(), "bf16"])
        values = tf.stack((
            tf.full_like(scalar, value=1.5),
            tf.full_like(scalar, value=448.0),
            tf.full_like(scalar, value=-448.0),
            scalar,
            tf.full_like(scalar, value=256.0),
            tf.full_like(scalar, value=-3.0),
            tf.full_like(scalar, value=100.0),
            tf.full_like(scalar, value=7.0),
        ), axis=0)
        return tf.cast(tf.cast(values, "fp8e4m3"), "bf16")


@module(entry="run", target=cpu.Target())
class Fp8e4m3Reference:
    @func
    def run():
        scalar = tf.zeros(Tensor[(), "bf16"])
        return tf.stack((
            tf.full_like(scalar, value=1.5),
            tf.full_like(scalar, value=448.0),
            tf.full_like(scalar, value=-448.0),
            scalar,
            tf.full_like(scalar, value=256.0),
            tf.full_like(scalar, value=-3.0),
            tf.full_like(scalar, value=96.0),
            tf.full_like(scalar, value=7.0),
        ), axis=0)


@module(entry="run", target=cpu.Target())
class CastF8e8m0:
    @func
    def run() -> Tensor[(6,), "f32"]:
        scalar = tf.zeros(Tensor[(), "f32"])
        values = tf.stack((
            tf.full_like(scalar, value=1.0),
            tf.full_like(scalar, value=2.0),
            tf.full_like(scalar, value=4.0),
            tf.full_like(scalar, value=0.5),
            tf.full_like(scalar, value=3.0),
            tf.full_like(scalar, value=100.0),
        ), axis=0)
        return tf.cast(tf.cast(values, "f8e8m0"), "f32")


@module(entry="run", target=cpu.Target())
class F8e8m0Reference:
    @func
    def run():
        scalar = tf.zeros(Tensor[(), "f32"])
        return tf.stack((
            tf.full_like(scalar, value=1.0),
            tf.full_like(scalar, value=2.0),
            tf.full_like(scalar, value=4.0),
            tf.full_like(scalar, value=0.5),
            tf.full_like(scalar, value=4.0),
            tf.full_like(scalar, value=128.0),
        ), axis=0)
