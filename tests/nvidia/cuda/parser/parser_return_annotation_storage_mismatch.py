from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
def annotated(
    x: Tensor[(8, 16), "f32"],
) -> Tensor[(8, 16), "f32", None, "smem"]:
    return tf.mul(x, x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: return annotation is not compatible with the inferred body type: annotation TensorType(shape=(8, 16), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=None, storage=<StorageKind.SMEM: 3>), body TensorType(shape=(8, 16), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=Layout(shape=(8, 16), strides=(16, 1)), storage=<StorageKind.GMEM: 2>) (role 'func') at {{.*}}/parser_return_annotation_storage_mismatch.py:[[# @LINE - 6]]:1
