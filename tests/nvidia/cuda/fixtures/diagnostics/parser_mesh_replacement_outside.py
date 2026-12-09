"""Mesh replacement rejected where its selection exceeds the enclosing mesh scope."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyOutsideReach:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:64] as _first:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[64:96] as _copier:
                        return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
