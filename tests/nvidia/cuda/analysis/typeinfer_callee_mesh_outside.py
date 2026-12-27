"""Mesh replacement rejected where its selection exceeds the enclosing mesh scope."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CalleeOutsideCaller:
    @func
    def put(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
            with flat[64:65] as _writer:
                return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:32] as _first:
                return put(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: MeshRegion: replacement scope selects runs {'thread': (128, 0)}, outside parent scope runs {'thread': (32, 0)}; both must be continuous and each replacement selection must be contained in its parent selection
# CHECK: at {{.*}}/typeinfer_callee_mesh_outside.py:[[# @LINE - 12]]:9
