# RUN: roundtrip %s:ArangeI32
# RUN: evaluate %s:ArangeI32 %s:CoordinatesI32
# RUN: evaluate %s:ArangeI64 %s:CoordinatesI64
# RUN: evaluate %s:Copy %s:Identity
# RUN: evaluate %s:ReduceStore %s:Sum
# RUN: tilefoundry analyze %s:Copy %t.copy.json --memory --json
# RUN: json_facts %t.copy.json | filecheck %s --check-prefix=TRAFFIC
# TRAFFIC: $.functions[0].calls[{{[0-9]+}}].memory.operands[0].read = 8
# TRAFFIC: $.functions[0].calls[{{[0-9]+}}].memory.operands[1].write = 8

"""Scheduled instructions retain their logical values and their single-issue traffic."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 2), Topology("thread", 32))


def arange(dtype):
    @module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
    class Arange:
        @func
        def run():
            with Mesh(("cta",), layout=(2,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                    dst = tf.empty(Tensor[(8,), dtype, "rmem"])
                    return tf.schedule((dst,), op=T.arange(start=3, step=2))

    @module(entry="run", target=_TARGET)
    class Coordinates:
        @func
        def run():
            return tf.cast(tf.arange(Tensor[(8,), "i64"]) * 2 + 3, dtype)

    return Arange, Coordinates


ArangeI32, CoordinatesI32 = arange("i32")
ArangeI64, CoordinatesI64 = arange("i64")


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Copy:
    @func
    def run(x: Tensor[(4,), "bf16"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                dst = tf.empty(Tensor[(4,), "bf16", "smem"])
                return tf.schedule((x, dst), op=T.copy_async(), repeat=(1,), order=(0,))


@module(entry="run", target=_TARGET)
class Identity:
    @func
    def run(x: Tensor[(4,), "bf16"]):
        return x


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class ReduceStore:
    @func
    def run(dst: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as blocks:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                part = tf.empty(Tensor[(64, 64), "f32", (64, 64) @ {blocks.block @ P("sum")}, "smem"])
                part = tf.full_like(part, value=2.0)
                return tf.schedule((part, dst), op=T.copy_reduce_async_tensor())


@module(entry="run", target=_TARGET)
class Sum:
    @func
    def run(dst: Tensor[(64, 64), "f32"]):
        return dst + 2.0
