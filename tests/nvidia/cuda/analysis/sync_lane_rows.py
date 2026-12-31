# REQUIRES: sm89
# RUN: roundtrip %s:Sm89LaneRows
# RUN: execute %s:Sm89LaneRows %s:ReferenceLaneRows
# RUN: tilefoundry schedule finalize %s:LaneRows %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*}}T.sync({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:    def gemm({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:            with Mesh(("thread",), layout=(32,), names=("lane",)) as scope:
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                T.copy({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}

"""Each lane stages its own row through shared memory, in a loop whose trip count is its lane.

A lane reads back only the bytes it wrote, so it needs no barrier; none could
sit in that loop. ``staged_dynamic_inner`` is the same loop with every lane on
one row, which is refused.
"""

from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LaneRows:
    @func
    def gemm(x: Tensor[(32, 8), "bf16"]) -> Tensor[(32, 8), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                held = tf.schedule(
                    (x, tf.empty(Tensor[(32, 8), "bf16", ((32 @ threads.lane, 8), (0, 1)), "rmem"])),
                    op=T.copy(),
                )
                for _i in range(2):
                    for _j in range(threads.lane):
                        row = tf.schedule(
                            (
                                held,
                                tf.empty(
                                    Tensor[(32, 8), "bf16", ((32 @ threads.lane, 8), (8, 1)), "smem"]
                                ),
                            ),
                            op=T.copy(),
                        )
                        held = tf.schedule(
                            (
                                row,
                                tf.empty(
                                    Tensor[(32, 8), "bf16", ((32 @ threads.lane, 8), (0, 1)), "rmem"]
                                ),
                            ),
                            op=T.copy(),
                        )
                output = tf.zeros(Tensor[(32, 8), "bf16"])
                return tf.insert_slice(output, held, (0, 0))


Sm89LaneRows = _replace_target(LaneRows, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceLaneRows:
    @func
    def run(x: Tensor[(32, 8), "bf16"]):
        return x
