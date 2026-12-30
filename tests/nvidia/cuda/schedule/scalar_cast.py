# RUN: roundtrip %s:CastLoopIndex
# RUN: tilefoundry schedule finalize %s:CastLoopIndex %t.CastLoopIndex.py
# RUN: execute %t.CastLoopIndex.py:CastLoopIndex %s:ReferenceLoop --writes out
# RUN: tilefoundry schedule finalize %s:CastMeshCoordinate %t.CastMeshCoordinate.py
# RUN: execute %t.CastMeshCoordinate.py:CastMeshCoordinate %s:ReferenceCoordinate --writes out
# RUN: tilefoundry schedule finalize %s:ReadMeshCoordinate %t.ReadMeshCoordinate.py
# RUN: execute %t.ReadMeshCoordinate.py:ReadMeshCoordinate %s:ReferenceIntegerCoordinate --writes out

"""Use scalar casts of a loop index and a mesh coordinate as tensor operands."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class CastLoopIndex:
    @func
    def run(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)) as lanes:
                acc = tf.schedule((x, tf.empty(Tensor[(32,), "f32", (32 @ lanes.lane,), "rmem"])), op=T.copy())
                for i in range(4):
                    acc = acc + tf.cast(i, "f32")
                return tf.schedule((acc, tf.empty(Tensor[(32,), "f32"])), op=T.copy())


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class CastMeshCoordinate:
    @func
    def run(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)) as lanes:
                tile = tf.schedule((x, tf.empty(Tensor[(32,), "f32", (32 @ lanes.lane,), "rmem"])), op=T.copy())
                return tf.schedule((tile + tf.cast(lanes.lane, "f32"), tf.empty(Tensor[(32,), "f32"])), op=T.copy())


@module(entry="run", target=TARGET, topologies=TOPOLOGIES)
class ReadMeshCoordinate:
    @func
    def run(x: Tensor[(32,), "i64"]) -> Tensor[(32,), "i64"]:
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)) as lanes:
                tile = tf.schedule((x, tf.empty(Tensor[(32,), "i64", (32 @ lanes.lane,), "rmem"])), op=T.copy())
                return tf.schedule((tile + lanes.lane, tf.empty(Tensor[(32,), "i64"])), op=T.copy())


@module(entry="run", target=TARGET)
class ReferenceLoop:
    @func
    def run(x: Tensor[(32,), "f32"]):
        return x + 6.0


@module(entry="run", target=TARGET)
class ReferenceCoordinate:
    @func
    def run(x: Tensor[(32,), "f32"]):
        out = tf.zeros(Tensor[(32,), "f32"])
        for i in range(32):
            out = tf.insert_slice(out, x[i:i + 1] + tf.cast(i, "f32"), (i,))
        return out


@module(entry="run", target=TARGET)
class ReferenceIntegerCoordinate:
    @func
    def run(x: Tensor[(32,), "i64"]):
        out = tf.zeros(Tensor[(32,), "i64"])
        for i in range(32):
            out = tf.insert_slice(out, x[i:i + 1] + i, (i,))
        return out
