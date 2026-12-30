# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "total:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.metal.reduce"
# CHECK-DAG: $.lines[0].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[0].candidates[0].path[0].value = "SUM"
# CHECK-DAG: $.lines[0].candidates[0].path[1].name = "dtype"
# CHECK-DAG: $.lines[0].candidates[0].path[1].value = "f32"
# CHECK-DAG: $.lines[0].candidates[0].path[2].name = "groups"
# CHECK-DAG: $.lines[0].candidates[0].path[2].value = "2"
# CHECK-DAG: $.lines[0].candidates[0].path[3].name = "width"
# CHECK-DAG: $.lines[0].candidates[0].path[3].value = "32"
# CHECK-DAG: $.lines[1].line = "brain_total:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].refused[0].id = "T.metal.reduce"
# CHECK-DAG: $.lines[1].refused[0].reason = "{{.*}}dtype{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.gpu"
# ABSENT-NOT: $.lines[1].candidates[{{[0-9]+}}].id = "T.metal.reduce"

"""Two SIMD groups combine a per-lane Partial(sum); Metal has no bf16 SIMD reduction."""
from tilefoundry.dsl import *
from tilefoundry_apple import metal

SIMDGROUPS = Mesh((Topology("thread", 64),), layout=Layout(((2, 32),), ((32, 1),)))
PARTIAL_SUM = ShardLayout(Layout((2, 1), (0, 0)), (S(0), P("sum")), SIMDGROUPS)


@module(entry="hir_reduce", target=metal.Target("apple.m2_pro.gpu"),
        topologies=(Topology("threadgroup", 1), Topology("thread", 64)))
class Program:
    @func
    def hir_reduce(
        single: Tensor[(2, 1), "f32", PARTIAL_SUM, "rmem"],
        brain: Tensor[(2, 1), "bf16", PARTIAL_SUM, "rmem"],
    ):
        with Mesh(("thread",), layout=Layout(((2, 32),), ((32, 1),))) as simd:
            total = tf.reshard(single, ShardLayout(Layout((2, 1), (0, 0)), (S(0), B()), simd), "rmem")
            brain_total = tf.reshard(brain, ShardLayout(Layout((2, 1), (0, 0)), (S(0), B()), simd), "rmem")
            return total, brain_total
