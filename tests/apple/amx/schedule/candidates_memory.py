# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "load:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[1].id = "T.amx.ldx_v2"
# CHECK-DAG: $.lines[0].candidates[1].path[2].name = "dtype"
# CHECK-DAG: $.lines[0].candidates[1].path[2].value = "f32"
# CHECK-DAG: $.lines[0].candidates[1].path[0].name = "count"
# CHECK-DAG: $.lines[0].candidates[1].path[0].value = "ONE"
# CHECK-DAG: $.lines[0].candidates[2].id = "T.amx.ldy_v2"
# CHECK-DAG: $.lines[0].candidates[2].path[2].name = "dtype"
# CHECK-DAG: $.lines[0].candidates[2].path[2].value = "f32"
# CHECK-DAG: $.lines[0].candidates[2].path[0].name = "count"
# CHECK-DAG: $.lines[0].candidates[2].path[0].value = "ONE"
# CHECK-DAG: $.lines[0].candidates[3].id = "T.amx.ldz"
# CHECK-DAG: $.lines[0].candidates[3].path[2].name = "dtype"
# CHECK-DAG: $.lines[0].candidates[3].path[2].value = "f32"
# CHECK-DAG: $.lines[0].candidates[3].path[0].name = "count"
# CHECK-DAG: $.lines[0].candidates[3].path[0].value = "ONE"
# CHECK-DAG: $.lines[1].line = "load_interleaved:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[1].id = "T.amx.ldzi"
# CHECK-DAG: $.lines[1].candidates[1].path[2].name = "dtype"
# CHECK-DAG: $.lines[1].candidates[1].path[2].value = "f32"
# CHECK-DAG: $.lines[2].line = "store:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[1].id = "T.amx.stx"
# CHECK-DAG: $.lines[2].candidates[1].path[2].name = "dtype"
# CHECK-DAG: $.lines[2].candidates[1].path[2].value = "f32"
# CHECK-DAG: $.lines[2].candidates[1].path[0].name = "count"
# CHECK-DAG: $.lines[2].candidates[1].path[0].value = "ONE"
# CHECK-DAG: $.lines[2].candidates[2].id = "T.amx.sty"
# CHECK-DAG: $.lines[2].candidates[2].path[2].name = "dtype"
# CHECK-DAG: $.lines[2].candidates[2].path[2].value = "f32"
# CHECK-DAG: $.lines[2].candidates[2].path[0].name = "count"
# CHECK-DAG: $.lines[2].candidates[2].path[0].value = "ONE"
# CHECK-DAG: $.lines[2].candidates[3].id = "T.amx.stz"
# CHECK-DAG: $.lines[2].candidates[3].path[2].name = "dtype"
# CHECK-DAG: $.lines[2].candidates[3].path[2].value = "f32"
# CHECK-DAG: $.lines[2].candidates[3].path[0].name = "count"
# CHECK-DAG: $.lines[2].candidates[3].path[0].value = "ONE"
# CHECK-DAG: $.lines[3].line = "store_interleaved:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].candidates[1].id = "T.amx.stzi"
# CHECK-DAG: $.lines[3].candidates[1].path[2].name = "dtype"
# CHECK-DAG: $.lines[3].candidates[1].path[2].value = "f32"
# CHECK-DAG: $.lines[4].line = "bad_load:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].refused[2].id = "T.amx.ldx_v2"
# CHECK-DAG: $.lines[4].refused[2].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[5].line = "bad_store:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].refused[6].id = "T.amx.stx"
# CHECK-DAG: $.lines[5].refused[6].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[9].line = "identity_cast:{{[0-9]+}}"
# CHECK-DAG: $.lines[9].candidates[0].id = "T.amx.extrx_v2"
# CHECK-DAG: $.lines[9].candidates[0].path[1].name = "src_dtype"
# CHECK-DAG: $.lines[9].candidates[0].path[1].value = "f32"
# CHECK-DAG: $.lines[9].candidates[0].path[2].name = "dst_dtype"
# CHECK-DAG: $.lines[9].candidates[0].path[2].value = "f32"
# CHECK-DAG: $.lines[9].refused[1].id = "T.amx.extry_v2"
# CHECK-DAG: $.lines[9].refused[1].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[6].line = "float_extract:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].candidates[1].id = "T.amx.extrx_v2"
# CHECK-DAG: $.lines[6].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[6].candidates[1].path[0].value = "FLOAT"
# CHECK-DAG: $.lines[6].candidates[1].path[1].name = "src_dtype"
# CHECK-DAG: $.lines[6].candidates[1].path[1].value = "f32"
# CHECK-DAG: $.lines[6].candidates[1].path[2].name = "dst_dtype"
# CHECK-DAG: $.lines[6].candidates[1].path[2].value = "f16"
# CHECK-DAG: $.lines[7].line = "integer_extract:{{[0-9]+}}"
# CHECK-DAG: $.lines[7].candidates[1].id = "T.amx.extrx_v2"
# CHECK-DAG: $.lines[7].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[7].candidates[1].path[0].value = "INTEGER"
# CHECK-DAG: $.lines[7].candidates[1].path[1].name = "src_dtype"
# CHECK-DAG: $.lines[7].candidates[1].path[1].value = "i32"
# CHECK-DAG: $.lines[7].candidates[1].path[2].name = "dst_dtype"
# CHECK-DAG: $.lines[7].candidates[1].path[2].value = "i16"
# CHECK-DAG: $.lines[8].line = "vertical_extract:{{[0-9]+}}"
# CHECK-DAG: $.lines[8].candidates[1].id = "T.amx.extry_v2"
# CHECK-DAG: $.lines[8].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[8].candidates[1].path[0].value = "FLOAT"
# CHECK-DAG: $.lines[8].candidates[1].path[1].name = "src_dtype"
# CHECK-DAG: $.lines[8].candidates[1].path[1].value = "f32"
# CHECK-DAG: $.lines[8].candidates[1].path[2].name = "dst_dtype"
# CHECK-DAG: $.lines[8].candidates[1].path[2].value = "f16"
# CHECK-DAG: $.lines[10].line = "float_cast:{{[0-9]+}}"
# CHECK-DAG: $.lines[10].refused[0].id = "T.amx.extrx_v2"
# CHECK-DAG: $.lines[10].refused[0].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[10].refused[1].id = "T.amx.extry_v2"
# CHECK-DAG: $.lines[10].refused[1].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[11].line = "integer_cast:{{[0-9]+}}"
# CHECK-DAG: $.lines[11].refused[0].id = "T.amx.extrx_v2"
# CHECK-DAG: $.lines[11].refused[0].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.lines[11].refused[1].id = "T.amx.extry_v2"
# CHECK-DAG: $.lines[11].refused[1].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro"
# CHECK-DAG: $.lines[0].scope = "per thread"
# CHECK-DAG: $.lines[1].scope = "per thread"
# CHECK-DAG: $.lines[2].scope = "per thread"
# CHECK-DAG: $.lines[3].scope = "per thread"
# CHECK-DAG: $.lines[4].scope = "per thread"
# CHECK-DAG: $.lines[5].scope = "per thread"
# CHECK-DAG: $.lines[6].scope = "per thread"
# CHECK-DAG: $.lines[7].scope = "per thread"
# CHECK-DAG: $.lines[8].scope = "per thread"
# CHECK-DAG: $.lines[9].scope = "per thread"
# CHECK-DAG: $.lines[10].scope = "per thread"
# CHECK-DAG: $.lines[11].scope = "per thread"
# ABSENT-NOT: $.lines[4].candidates[{{[0-9]+}}].id = "T.amx.ldx_v2"
# ABSENT-NOT: $.lines[5].candidates[{{[0-9]+}}].id = "T.amx.stx"
# ABSENT-NOT: $.lines[9].candidates[{{[0-9]+}}].id = "T.amx.extry_v2"
# ABSENT-NOT: $.lines[10].candidates[{{[0-9]+}}].id = "T.amx.extrx_v2"
# ABSENT-NOT: $.lines[10].candidates[{{[0-9]+}}].id = "T.amx.extry_v2"
# ABSENT-NOT: $.lines[11].candidates[{{[0-9]+}}].id = "T.amx.extrx_v2"
# ABSENT-NOT: $.lines[11].candidates[{{[0-9]+}}].id = "T.amx.extry_v2"

"""Memory transfers and exact HIR cast/reshard boundaries.

A cast keeps its logical shape. It must not silently discard the extra Z
lanes consumed by EXTRX/EXTRY conversion modes.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import amx


@module(entry="hir_memory", target=amx.Target(), topologies=(Topology("thread", 12),))
class Program:
    @func
    def hir_memory(
        memory: Tensor[(1, 16), "f32", ((1, 16), (16, 1)), "gmem"],
        registers: Tensor[(1, 16), "f32", ((1, 16), (16, 1)), "rmem"],
        interleaved: Tensor[(1, 16), "f32", Layout((1, (8, 2)), (0, (1, 16))), "rmem"],
        bad_stride: Tensor[(1, 16), "f32", ((1, 16), (0, 2)), "gmem"],
        extract_float: Tensor[(1, 32), "f32", Layout((1, (16, 2)), (1024, (1, 16))), "rmem"],
        extract_int: Tensor[(1, 32), "i32", Layout((1, (16, 2)), (1024, (1, 16))), "rmem"],
        extract_vertical: Tensor[(1, 32), "f32", Layout((1, (16, 2)), (16, (64, 16))), "rmem"],
        z_float: Tensor[(1, 4, 16), "f32", ((1, 4, 16), (1024, 16, 1)), "rmem"],
        z_int: Tensor[(1, 4, 16), "i32", ((1, 4, 16), (1024, 16, 1)), "rmem"],
    ):
        with Mesh(("thread",), layout=(2,), names=("worker",)) as _threads:
            load = tf.reshard(memory, ((1, 16), (16, 1)), "rmem")
            load_interleaved = tf.reshard(memory, Layout((1, (8, 2)), (0, (1, 16))), "rmem")
            store = tf.reshard(registers, ((1, 16), (16, 1)), "gmem")
            store_interleaved = tf.reshard(interleaved, ((1, 16), (16, 1)), "gmem")
            bad_load = tf.reshard(bad_stride, ((1, 16), (0, 1)), "rmem")
            bad_store = tf.reshard(registers, ((1, 16), (0, 2)), "gmem")
            float_extract = tf.cast(extract_float, "f16")
            integer_extract = tf.cast(extract_int, "i16")
            vertical_extract = tf.cast(extract_vertical, "f16")
            identity_cast = tf.cast(registers, "f32")
            float_cast = tf.cast(z_float, "f16")
            integer_cast = tf.cast(z_int, "i16")
            return load, load_interleaved, store, store_interleaved, bad_load, bad_store, float_extract, integer_extract, vertical_extract, identity_cast, float_cast, integer_cast
