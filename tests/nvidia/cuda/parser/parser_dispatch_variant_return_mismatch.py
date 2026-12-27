from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

size = DimVar("prototype_mismatch_size", 1, 8)


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class IncompatibleVariant:
    @func
    def root(
        x: Tensor[(size,), "f32"],
    ) -> Tuple[Tensor[(size,), "f32"], Tensor[(size,), "f32"]]:
        pass

    @root.specialize(pattern.Range("prototype_mismatch_size", 1, 8))
    def scalar(x: Tensor[(size,), "f32"]):
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variant body type TensorType(shape=(DimVar(name='prototype_mismatch_size', lo=1, hi=8),), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=Layout(shape=(DimVar(name='prototype_mismatch_size', lo=1, hi=8),), strides=(1,)), storage=<StorageKind.GMEM: 2>) is not compatible with dispatch return contract TupleType(fields=(TensorType(shape=(DimVar(name='prototype_mismatch_size', lo=1, hi=8),), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=None, storage=<StorageKind.GMEM: 2>), TensorType(shape=(DimVar(name='prototype_mismatch_size', lo=1, hi=8),), dtype=FloatDType(name='f32', bit_width=32, exponent_bits=8, mantissa_bits=23), layout=None, storage=<StorageKind.GMEM: 2>))) (role 'variant') at {{.*}}/parser_dispatch_variant_return_mismatch.py:[[# @LINE - 4]]:5
