# RUN: roundtrip %s:GEMM_RELU_GEMM_UNTILED
# RUN: tilefoundry schedule candidates %s %t.json --json 2>&1 | filecheck %s --check-prefix=QUIET --allow-empty
# SITES_CANDIDATES-DAG: $.lines length = 3
# RUN: json_facts %t.json | filecheck %s --check-prefix=SITES_CANDIDATES --match-full-lines
# SITES_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SITES_CANDIDATES-DAG: $.lines[0].op = "tf.matmul"
# SITES_CANDIDATES-DAG: $.lines[0].candidates = []
# SITES_CANDIDATES-DAG: $.lines[0].refused[1].id = "T.cuda.sm80.Mma"
# SITES_CANDIDATES-DAG: $.lines[0].refused[2].id = "T.cuda.sm89.Mma"
# SITES_CANDIDATES-DAG: $.lines[0].refused[0].id = "T.cuda.sm90.Wgmma"
# SITES_CANDIDATES-DAG: $.lines[2].op = "tf.matmul"
# SITES_CANDIDATES-DAG: $.lines[2].candidates = []
# SITES_CANDIDATES-DAG: $.lines[2].refused[1].id = "T.cuda.sm80.Mma"
# SITES_CANDIDATES-DAG: $.lines[2].refused[2].id = "T.cuda.sm89.Mma"
# SITES_CANDIDATES-DAG: $.lines[2].refused[0].id = "T.cuda.sm90.Wgmma"

# RUN: json_facts %t.json --key /source | filecheck %s --check-prefix=SOURCE --match-full-lines -DSOURCE=%s

# QUIET-NOT: {{.+}}
# SOURCE: [[SOURCE]]

"""The untiled baseline with both right-hand operands in NK layout."""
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
            x = tf.matmul(a, b, b_layout="NK")
            y = tf.relu(x)
            return tf.matmul(y, c, b_layout="NK")
