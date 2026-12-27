"""Mesh replacement rejected where its selection exceeds the enclosing mesh scope."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64
TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 4), Topology("thread", 32))


@module(entry="store", target=TARGET, topologies=TOPOLOGIES)
class FillOutsideReach:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(4,), names=("block",)) as ctas:
            with ctas[1:4] as _late:
                with Mesh(ctas[0:2], layout=(2,), names=("block",)) as first:
                    with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                        out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                        for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                            staged = tf.zeros(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                            tile = tf.schedule(
                                (staged, tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])), op=T.copy_async_tensor()
                            )
                            out = tf.insert_slice(out, tile, (row, 0))
                        return out

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: replacement scope selects runs {'cta': (2, 0)}, outside parent scope runs {'cta': (3, 1)}; both must be continuous and each replacement selection must be contained in its parent selection (role 'mesh') at {{.*}}/parser_mesh_replacement_cta.py:[[# @LINE - 12]]:22
