# RUN: roundtrip %s:GEMM_RELU_GEMM_UNTILED
# SCHEDULE_CANDIDATES-DAG: $.lines length = 3
# RUN: tilefoundry schedule candidates %s:GEMM_RELU_GEMM_UNTILED %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].candidates = []
# SCHEDULE_CANDIDATES-DAG: $.lines[0].refused[1].id = "T.cuda.sm80.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].refused[2].id = "T.cuda.sm89.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].refused[0].id = "T.cuda.sm90.Wgmma"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].candidates = []
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[1].id = "T.cuda.sm80.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[2].id = "T.cuda.sm89.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[0].id = "T.cuda.sm90.Wgmma"

"""Untiled baseline retained for the original placement regression workflow."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 512)))
class GEMM_RELU_GEMM_UNTILED:
    @func
    def gemm(a: Tensor[(1024, 2048), "bf16"],
             b: Tensor[(2048, 2048), "bf16"],
             c: Tensor[(2048, 2048), "bf16"]) -> Tensor[(1024, 2048), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("g",)) as _cta:
            x = tf.matmul(a, b)
            y = tf.relu(x)
            return tf.matmul(y, c)
