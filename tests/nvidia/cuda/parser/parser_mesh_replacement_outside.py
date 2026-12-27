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

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: replacement scope selects runs {'thread': (128, 0)}, outside parent scope runs {'thread': (64, 0)}; both must be continuous and each replacement selection must be contained in its parent selection (role 'mesh') at {{.*}}/parser_mesh_replacement_outside.py:[[# @LINE - 5]]:22
