# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[2].line = "single:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[0].id = "T.metal.matmul"
# CHECK-DAG: $.lines[2].candidates[0].path[0].name = "dtype"
# CHECK-DAG: $.lines[2].candidates[0].path[0].value = "f32"
# CHECK-DAG: $.lines[2].candidates[0].path[1].name = "groups"
# CHECK-DAG: $.lines[2].candidates[0].path[1].value = "2"
# CHECK-DAG: $.lines[5].line = "integer:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].refused[0].id = "T.metal.matmul"
# CHECK-DAG: $.lines[5].refused[0].reason = "{{.*}}dtype{{.*}}"
# CHECK-DAG: $.lines[6].line = "memory:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].refused[0].id = "T.metal.matmul"
# CHECK-DAG: $.lines[6].refused[0].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.gpu"
# ABSENT-NOT: $.lines[5].candidates[{{[0-9]+}}].id = "T.metal.matmul"
# ABSENT-NOT: $.lines[6].candidates[{{[0-9]+}}].id = "T.metal.matmul"

"""8x8 matrix products of two SIMD groups on fragments loaded from device memory.

Metal has no integer matrix product, and a product of device-memory operands
is no SIMD-group instruction.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import metal


@module(entry="hir_matmul", target=metal.Target("apple.m2_pro.gpu"),
        topologies=(Topology("threadgroup", 1), Topology("thread", 64)))
class Program:
    @func
    def hir_matmul(
        a: Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"],
        b: Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"],
        ai: Tensor[(2, 8, 8), "i32", ((2, 8, 8), (64, 8, 1)), "gmem"],
        bi: Tensor[(2, 8, 8), "i32", ((2, 8, 8), (64, 8, 1)), "gmem"],
    ):
        with Mesh(("thread",), layout=Layout(((2, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),))) as simd:
            fragment = ShardLayout(
                Layout((2, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))), (S(0), S(4), S(2), S(3), S(1)), simd
            )
            single = tf.matmul(tf.reshard(a, fragment, "rmem"), tf.reshard(b, fragment, "rmem"))
            integer = tf.matmul(tf.reshard(ai, fragment, "rmem"), tf.reshard(bi, fragment, "rmem"))
            memory = tf.matmul(a, b)
            return single, integer, memory
