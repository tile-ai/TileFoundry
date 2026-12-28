# RUN: analyze %s:LoopOutputs --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not lower %s:LoopOutputs --contracts 2>&1 | filecheck %s --check-prefix=REFUSAL

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 8

# REFUSAL: {{^}}LoweringError: {{.*}}return leaf (2,) shares storage with another output

"""Repeat an output leaf and reuse an induction name in a second loop."""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LoopOutputs:
    @func
    def gemm(
        x: Tensor[(2, 4), "bf16"],
    ) -> Tuple[Tensor[(2, 4), "bf16"], Tensor[(2, 4), "bf16"], Tensor[(2, 4), "bf16"]]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                direct = tf.zeros(Tensor[(2, 4), "bf16"])
                for row in range(2):
                    landing = tf.empty(Tensor[(1, 4), "bf16", Layout((1, 4), (4, 1)), "smem"])
                    with threads[0:1] as _writer:
                        update = tf.schedule((x[row : row + 1, :], landing), op=T.copy_async())
                    direct = tf.insert_slice(direct, update, (row, 0))
                scratch = x
                for row in range(2):
                    scratch = tf.zeros(Tensor[(2, 4), "bf16"])
                    landing = tf.empty(Tensor[(1, 4), "bf16", Layout((1, 4), (4, 1)), "smem"])
                    with threads[0:1] as _writer:
                        update = tf.schedule((x[row : row + 1, :], landing), op=T.copy_async())
                    scratch = tf.insert_slice(scratch, update, (row, 0))
                return direct, scratch, direct
