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
