# RUN: roundtrip %s:Ballot
# RUN: evaluate %s:Ballot %s:BallotReference
# RUN: evaluate %s:Prefix %s:PrefixReference
# RUN: evaluate %s:Reduce %s:ReduceReference
# RUN: evaluate %s:Shuffle %s:ShuffleReference
# RUN: evaluate %s:ShuffleFill %s:ShuffleFillReference
# RUN: not evaluate %s:ShuffleOutside %s:OutsideReference 2>&1 | filecheck %s
# RUN: not evaluate %s:ShuffleFillOutside %s:OutsideReference 2>&1 | filecheck %s
# CHECK: EvalError: {{.*}}outside the group

"""SIMD evaluation with independent arithmetic, including a high unsigned lane."""

from tests.apple.metal.schedule.Inputs.ballot import PER_LANE
from tests.apple.metal.schedule.Inputs.ballot import Program as BallotInner
from tests.apple.metal.schedule.Inputs.prefix import Program as PrefixInner
from tests.apple.metal.schedule.Inputs.reduce import PARTIAL_SUM
from tests.apple.metal.schedule.Inputs.reduce import Program as ReduceInner
from tests.apple.metal.schedule.Inputs.shuffle import UNIFORM
from tests.apple.metal.schedule.Inputs.shuffle import Program as ShuffleInner
from tests.apple.metal.schedule.Inputs.shuffle_fill import Program as ShuffleFillInner
from tests.apple.metal.schedule.Inputs.shuffle_fill_outside import (
    Program as ShuffleFillOutsideInner,
)
from tests.apple.metal.schedule.Inputs.shuffle_outside import Program as ShuffleOutsideInner
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import metal

_TARGET = metal.Target("apple.m2_pro.gpu")
_TOPOLOGIES = (Topology("threadgroup", 1), Topology("thread", 64))


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Ballot:
    inner = ModuleList(BallotInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        even = tf.cmp_eq(lane % tf.cast(2, "i32"), tf.cast(0, "i32"))
        votes = tf.reshard(tf.stack((even, even), axis=0), layout=PER_LANE, storage="rmem")
        return inner(votes)


@module(entry="run", target=cpu.Target())
class BallotReference:
    @func
    def run():
        bits = tf.reshape(tf.arange(Tensor[(1,), "i64"], start=1431655765), new_shape=(1, 1))
        return tf.cast(tf.concat((bits, bits), axis=0), "u32")


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Prefix:
    inner = ModuleList(PrefixInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        wide = tf.where(tf.cmp_eq(lane, tf.cast(7, "i32")), tf.cast(4294967280, "i64"), tf.cast(lane, "i64"))
        wide = tf.cast(wide, "u32")
        values = tf.reshard(tf.stack((lane, lane), axis=0), layout=PER_LANE, storage="rmem")
        wides = tf.reshard(tf.stack((wide, wide), axis=0), layout=PER_LANE, storage="rmem")
        return inner(values, wides)


@module(entry="run", target=cpu.Target())
class PrefixReference:
    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i64"])
        exclusive = tf.cast(lane * (lane - 1) // 2, "i32")
        correction = tf.where(tf.cmp_ge(lane, tf.cast(7, "i64")), tf.cast(4294967280 - 7, "i64"), tf.cast(0, "i64"))
        inclusive = tf.cast((lane * (lane + 1) // 2 + correction) % 4294967296, "u32")
        return tf.stack((exclusive, exclusive), axis=0), tf.stack((inclusive, inclusive), axis=0)


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Reduce:
    inner = ModuleList(ReduceInner)

    @func
    def run(partial: Tensor[(2, 1), "f32", PARTIAL_SUM, "rmem"]):
        lane = tf.arange(Tensor[(32,), "i32"])
        wide = tf.where(tf.cmp_eq(lane, tf.cast(7, "i32")), tf.cast(4294967280, "i64"), tf.cast(lane, "i64"))
        wide = tf.cast(wide, "u32")
        values = tf.reshard(tf.stack((lane, lane), axis=0), layout=PER_LANE, storage="rmem")
        wides = tf.reshard(tf.stack((wide, wide), axis=0), layout=PER_LANE, storage="rmem")
        return inner(values, wides, partial)


@module(entry="run", target=cpu.Target())
class ReduceReference:
    @func
    def run(partial: Tensor[(2, 1), "f32"]):
        ranks = tf.reshape(tf.arange(Tensor[(2,), "i64"]), new_shape=(2, 1))
        total = tf.cast(tf.full_like(ranks, value=496), "i32")
        largest = tf.cast(tf.full_like(ranks, value=31), "i32")
        wide_largest = tf.cast(tf.full_like(ranks, value=4294967280), "u32")
        return total, largest, wide_largest, partial


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Shuffle:
    inner = ModuleList(ShuffleInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        wide = tf.where(tf.cmp_eq(lane, tf.cast(7, "i32")), tf.cast(4294967280, "i64"), tf.cast(lane, "i64"))
        wide = tf.cast(wide, "u32")
        values = tf.reshard(tf.stack((lane, lane), axis=0), layout=PER_LANE, storage="rmem")
        wides = tf.reshard(tf.stack((wide, wide), axis=0), layout=PER_LANE, storage="rmem")
        one = tf.reshard(tf.cast(1, "u16"), layout=UNIFORM, storage="rmem")
        five = tf.reshard(tf.cast(5, "u16"), layout=UNIFORM, storage="rmem")
        return inner(values, wides, one, five)


@module(entry="run", target=cpu.Target())
class ShuffleReference:
    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i64"])
        down = tf.cast((lane + 1) % 32, "i32")
        five = tf.cast(tf.full_like(lane, value=5), "i32")
        up = tf.cast(tf.where(
            tf.cmp_eq(lane, tf.cast(8, "i64")), tf.cast(4294967280, "i64"), (lane + 31) % 32,
        ), "u32")
        return tf.stack((down, down), axis=0), tf.stack((five, five), axis=0), tf.stack((up, up), axis=0)


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class ShuffleFill:
    inner = ModuleList(ShuffleFillInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        values = tf.stack((lane, lane), axis=0)
        fill = tf.reshard(values + tf.cast(100, "i32"), layout=PER_LANE, storage="rmem")
        values = tf.reshard(values, layout=PER_LANE, storage="rmem")
        one = tf.reshard(tf.cast(1, "u16"), layout=UNIFORM, storage="rmem")
        return inner(values, fill, one)


@module(entry="run", target=cpu.Target())
class ShuffleFillReference:
    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        result = tf.where(tf.cmp_eq(lane % tf.cast(8, "i32"), tf.cast(0, "i32")), lane + tf.cast(107, "i32"), lane - tf.cast(1, "i32"))
        return tf.stack((result, result), axis=0)


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class ShuffleOutside:
    inner = ModuleList(ShuffleOutsideInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        values = tf.stack((lane, lane), axis=0)
        outside = tf.reshard(tf.cast(tf.full_like(values, value=40), "u16"), layout=PER_LANE, storage="rmem")
        values = tf.reshard(values, layout=PER_LANE, storage="rmem")
        return inner(values, outside)


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class ShuffleFillOutside:
    inner = ModuleList(ShuffleFillOutsideInner)

    @func
    def run():
        lane = tf.arange(Tensor[(32,), "i32"])
        values = tf.reshard(tf.stack((lane, lane), axis=0), layout=PER_LANE, storage="rmem")
        nine = tf.reshard(tf.cast(9, "u16"), layout=UNIFORM, storage="rmem")
        return inner(values, values, nine)


@module(entry="run", target=cpu.Target())
class OutsideReference:
    @func
    def run():
        return tf.zeros(Tensor[(2, 32), "i32"])
