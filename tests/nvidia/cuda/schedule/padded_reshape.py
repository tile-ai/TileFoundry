# RUN: roundtrip %s:ParameterDivision
# RUN: not tilefoundry schedule finalize %s:PaddedReshape %t.lowered.py 2>&1 | filecheck %s
# CHECK: non-affine address
# RUN: tilefoundry schedule finalize %s:ParameterDivision %t.parameter.py
# RUN: filecheck %s --input-file %t.parameter.py --check-prefix=PARAM
# PARAM: T.ptr_of({{[a-zA-Z_0-9]+}}[i // 4:i // 4 + 1]), layout=(8,), shape=(8,)

"""A reshape that merges the rows of a padded shared tile has no strided address."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class PaddedReshape:
    @func
    def gemm(x: Tensor[(2, 3), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                tile = tf.schedule((x, tf.empty(Tensor[(2, 3), "f32", ((2, 3), (4, 1)), "smem"])), op=T.copy())
                flat = tf.reshape(tile, (6,))
                return tf.schedule((flat, tf.empty(Tensor[(6,), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class ParameterDivision:
    @func
    def run(x: Tensor[(16,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                tile = tf.schedule((x, tf.empty(Tensor[(16,), "f32", "smem"])), op=T.copy())
                output = tf.empty(Tensor[(8,), "f32"])
                for i in range(8):
                    start = i // 4
                    output = tf.schedule((tile[start:start + 8], output), op=T.copy())
                return output
