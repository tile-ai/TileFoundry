# RUN: tilefoundry schedule candidates %s %t.json --json 2>&1 | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: json_facts %t.json --key /source | filecheck %s --check-prefix=SOURCE --match-full-lines -DSOURCE=%s
# RUN: analyze %s --details schedule | filecheck %s --check-prefix=SITES --match-full-lines

# QUIET-NOT: {{.+}}
# SOURCE: [[SOURCE]]

# SITES: details.sites.accepted_matmuls = 0
# SITES: details.sites.matmul_refusals length = 2
# SITES: details.sites.matmul_refusals[0] length = 3
# SITES: details.sites.matmul_refusals[0][0] = "T.cuda.sm80.Mma"
# SITES: details.sites.matmul_refusals[0][1] = "T.cuda.sm89.Mma"
# SITES: details.sites.matmul_refusals[0][2] = "T.cuda.sm90.Wgmma"
# SITES: details.sites.matmul_refusals[1] length = 3
# SITES: details.sites.matmul_refusals[1][0] = "T.cuda.sm80.Mma"
# SITES: details.sites.matmul_refusals[1][1] = "T.cuda.sm89.Mma"
# SITES: details.sites.matmul_refusals[1][2] = "T.cuda.sm90.Wgmma"
# SITES: details.sites.matmuls = 2
# SITES: details.sites.reshards = 0
# SITES: details.sites.target = "nvidia.h200_sxm"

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
