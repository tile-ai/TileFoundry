from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8),),
)
class LayoutUndefinedStorageMismatch:
    mesh = Mesh(("cta",), (8,), names=("b",))

    @func
    def stage(x: Tensor[(8, 8), "bf16", None, "smem"]):
        with mesh:
            return tf.add(x, x)

    @func
    def root(x: Tensor[(8, 8), "f32"]):
        with mesh:
            actual = tf.reshard(tf.cast(x, dtype="bf16"), (8, 8), "rmem")
            return stage(actual)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: FunctionRef: hir Function call 'stage': arg 0 type mismatch — callee param 'x' expects TensorType(shape=(8, 8), dtype=FloatDType(name='bf16', bit_width=16, exponent_bits=8, mantissa_bits=7), layout=None, storage=<StorageKind.SMEM: 3>), got TensorType(shape=(8, 8), dtype=FloatDType(name='bf16', bit_width=16, exponent_bits=8, mantissa_bits=7), layout=Layout(shape=(8, 8), strides=(8, 1)), storage=<StorageKind.RMEM: 4>)
# CHECK: at {{.*}}/parser_boundary_layout_undefined_storage.py:[[# @LINE - 4]]:20
