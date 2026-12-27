from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8),),
)
class AxisMismatch:
    mesh = Mesh(("cta",), (8,), names=("b",))

    @func
    def stage(x: Tensor[(8, 8 @ mesh.b), "f32", "smem"]):
        with mesh:
            return tf.add(x, x)

    @func
    def root(x: Tensor[(8, 8), "f32"]):
        with mesh:
            return stage(
                tf.reshard(x, (8 @ mesh.b, 8), "smem")
            )

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: FunctionRef: hir Function call 'stage': arg 0 type mismatch — callee param 'x' expects TensorType(shape=(8, 8), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=ShardLayout(layout=Layout(shape=(8, 8), strides=(1, 0)), attrs=(Split(axis=1),), mesh=Mesh(topologies=(Topology(name='cta', size=8),), layout=Layout(shape=((8,),), strides=((1,),)), names=('b',))), storage=<StorageKind.SMEM: 3>), got TensorType(shape=(8, 8), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=ShardLayout(layout=Layout(shape=(8, 8), strides=(0, 1)), attrs=(Split(axis=0),), mesh=Mesh(topologies=(Topology(name='cta', size=8),), layout=Layout(shape=((8,),), strides=((1,),)), names=('b',))), storage=<StorageKind.SMEM: 3>)
# CHECK: at {{.*}}/parser_boundary_split_axis_mismatch.py:[[# @LINE - 6]]:20
