# RUN: analyze %s:GEMM_RELU_GEMM_UNTILED --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: roundtrip %s:GEMM_RELU_GEMM_UNTILED

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.sites.accepted_matmuls = 0
# SCHEDULE: details.sites.matmul_refusals length = 2
# SCHEDULE: details.sites.matmul_refusals[0] length = 3
# SCHEDULE: details.sites.matmul_refusals[0][0] = "T.cuda.sm80.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][1] = "T.cuda.sm89.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][2] = "T.cuda.sm90.Wgmma"
# SCHEDULE: details.sites.matmul_refusals[1] length = 3
# SCHEDULE: details.sites.matmul_refusals[1][0] = "T.cuda.sm80.Mma"
# SCHEDULE: details.sites.matmul_refusals[1][1] = "T.cuda.sm89.Mma"
# SCHEDULE: details.sites.matmul_refusals[1][2] = "T.cuda.sm90.Wgmma"
# SCHEDULE: details.sites.matmuls = 2
# SCHEDULE: details.sites.reshards = 0
# SCHEDULE: details.sites.target = "nvidia.h200_sxm"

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
