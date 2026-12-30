# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "load:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[1].id = "T.metal.ldmatrix"
# CHECK-DAG: $.lines[0].candidates[1].path[0].name = "dtype"
# CHECK-DAG: $.lines[0].candidates[1].path[0].value = "f32"
# CHECK-DAG: $.lines[0].candidates[1].path[1].name = "groups"
# CHECK-DAG: $.lines[0].candidates[1].path[1].value = "2"
# CHECK-DAG: $.lines[0].candidates[1].path[3].name = "row_stride"
# CHECK-DAG: $.lines[0].candidates[1].path[3].value = "8"
# CHECK-DAG: $.lines[1].line = "store:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[1].id = "T.metal.stmatrix"
# CHECK-DAG: $.lines[1].candidates[1].path[0].name = "dtype"
# CHECK-DAG: $.lines[1].candidates[1].path[0].value = "f32"
# CHECK-DAG: $.lines[1].candidates[1].path[1].name = "groups"
# CHECK-DAG: $.lines[1].candidates[1].path[1].value = "2"
# CHECK-DAG: $.lines[1].candidates[1].path[3].name = "row_stride"
# CHECK-DAG: $.lines[1].candidates[1].path[3].value = "8"
# CHECK-DAG: $.lines[0].refused[9].id = "T.metal.stmatrix"
# CHECK-DAG: $.lines[0].refused[9].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.lines[1].refused[9].id = "T.metal.ldmatrix"
# CHECK-DAG: $.lines[1].refused[9].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.gpu"
# ABSENT-NOT: $.lines[0].candidates[{{[0-9]+}}].id = "T.metal.stmatrix"
# ABSENT-NOT: $.lines[1].candidates[{{[0-9]+}}].id = "T.metal.ldmatrix"

"""Two SIMD groups move one 8x8 matrix each between device memory and registers."""
from tilefoundry.dsl import *
from tilefoundry_apple import metal

SIMDGROUPS = Mesh((Topology("thread", 64),), layout=Layout(((2, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),)))
FRAGMENT = ShardLayout(Layout((2, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))), (S(0), S(4), S(2), S(3), S(1)), SIMDGROUPS)


@module(entry="hir_memory", target=metal.Target("apple.m2_pro.gpu"),
        topologies=(Topology("threadgroup", 1), Topology("thread", 64)))
class Program:
    @func
    def hir_memory(
        memory: Tensor[(2, 8, 8), "f32", ((2, 8, 8), (64, 8, 1)), "gmem"],
        registers: Tensor[(2, 8, 8), "f32", FRAGMENT, "rmem"],
    ):
        with Mesh(("thread",), layout=Layout(((2, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),))) as simd:
            load = tf.reshard(
                memory,
                ShardLayout(Layout((2, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))), (S(0), S(4), S(2), S(3), S(1)), simd),
                "rmem",
            )
            store = tf.reshard(registers, ((2, 8, 8), (64, 8, 1)), "gmem")
            return load, store
