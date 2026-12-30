# RUN: roundtrip %s:AlignedRuntime
# RUN: not tilefoundry schedule finalize %s:UnalignedConstant %t.finalized1.py 2>&1 | filecheck %s --check-prefix=ALIGNMENT
# RUN: not tilefoundry schedule finalize %s:UnalignedRuntime %t.finalized2.py 2>&1 | filecheck %s --check-prefix=ALIGNMENT
# RUN: tilefoundry schedule finalize %s:AlignedRuntime %t.aligned.py
# RUN: roundtrip %t.aligned.py
# ALIGNMENT: {{^}}tilefoundry: error: {{.*}}TMA shared window element offset {{.*}} requires 128-byte alignment

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class UnalignedConstant:
    @func
    def copy(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                root = tf.empty(Tensor[(12, 16), "bf16", (12, 16), "smem"])
                result = tf.empty(Tensor[(8, 16), "bf16"])
                for i in tf.tile(2, 1):
                    base = i + 0
                    value = tf.schedule((x, root[1:1 + 8, :]), op=T.copy_async_tensor())
                    result = tf.schedule((value, result), op=T.copy_async_tensor())
                return result


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class UnalignedRuntime:
    @func
    def copy(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                root = tf.empty(Tensor[(12, 16), "bf16", (12, 16), "smem"])
                result = tf.empty(Tensor[(8, 16), "bf16"])
                for i in tf.tile(2, 1):
                    base = i + 0
                    value = tf.schedule((x, root[base:base + 8, :]), op=T.copy_async_tensor())
                    result = tf.schedule((value, result), op=T.copy_async_tensor())
                return result


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class AlignedRuntime:
    @func
    def copy(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                root = tf.empty(Tensor[(12, 16), "bf16", (12, 16), "smem"])
                result = tf.empty(Tensor[(8, 16), "bf16"])
                for i in tf.tile(2, 1):
                    base = i + 0
                    value = tf.schedule((x, root[4 * base:4 * base + 8, :]), op=T.copy_async_tensor())
                    result = tf.schedule((value, result), op=T.copy_async_tensor())
                return result
