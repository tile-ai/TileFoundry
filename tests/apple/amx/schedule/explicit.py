# RUN: roundtrip %s:Program
# RUN: tilefoundry analyze %s | filecheck %s

# CHECK: indices: Tensor[(4,), "u8"{{.*}}]
# CHECK: with Mesh((Topology("thread", 12),), layout=(12,), names=("worker",))
# CHECK-DAG: op=T.amx.genlut_v2({{.*}}LOOKUP32_2
# CHECK-DAG: op=T.amx.extrx_v2({{.*}}COPY
# CHECK-DAG: op=T.amx.extry_v2({{.*}}COPY
# CHECK-DAG: op=T.amx.set()
# CHECK-DAG: op=T.amx.clr()

"""Lifecycle and packed lookup are explicit TIR, with no invented HIR sites."""
from tilefoundry.dsl import *
from tilefoundry_apple import amx
from tilefoundry_apple.amx.ir import tir


@module(entry="amx_explicit", target=amx.Target(), topologies=(Topology("thread", 12),))
class Program:
    @func
    def amx_explicit(
        token: Tensor[(1,), "u8", ((1,), (1,)), "rmem"],
        indices: Tensor[(4,), "u8", ((4,), (1,)), "rmem"],
        table: Tensor[(16,), "f32", ((16,), (1,)), "rmem"],
        copy_source: Tensor[(1, 16), "f32", ((1, 16), (0, 1)), "rmem"],
        extracted: Tensor[(1, 16), "f32", ((1, 16), (0, 1)), "rmem"],
        destination: Tensor[(16,), "f32", ((16,), (1,)), "rmem"],
    ):
        with Mesh(("thread",), layout=(12,), names=("worker",)) as _threads:
            enabled = tf.schedule((token,), op=T.amx.set())
            lookup = tf.schedule((indices, table, destination), op=T.amx.genlut_v2(mode=tir.LutMode.LOOKUP32_2, dtype=DType.f32))
            extracted_x = tf.schedule((copy_source, extracted), op=T.amx.extrx_v2(mode=tir.ExtractMode.COPY, src_dtype=DType.f32, dst_dtype=DType.f32))
            extracted_y = tf.schedule((copy_source, extracted_x), op=T.amx.extry_v2(mode=tir.ExtractMode.COPY, src_dtype=DType.f32, dst_dtype=DType.f32))
            disabled = tf.schedule((enabled,), op=T.amx.clr())
            return lookup, extracted_y, disabled
