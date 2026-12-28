# RUN: tilefoundry analyze %s:PaddedStages %t.analysis1.json --memory --json
# RUN: tilefoundry analyze %s:AlignedStages %t.aligned.json --memory --json
# RUN: json_facts %t.aligned.json | filecheck %s --check-prefix=ALIGNED --match-full-lines
# ALIGNED: $.functions[0].calls[1].memory.offsets length = 2
# ALIGNED: $.functions[0].calls[1].memory.offsets[0] = 0
# ALIGNED: $.functions[0].calls[1].memory.offsets[1] = 128
# RUN: not tilefoundry schedule candidates %s:PaddedStages %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[1].peak_bytes = 96

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:PaddedStages %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: build %s:PaddedStages --reload

"""A staged slot reserves its padded address span and its own alignment."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class PaddedStages:
    @func
    def gemm(x: Tensor[(2, 3), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                out = tf.zeros(Tensor[(2, 3), "f32"])
                for k in range(2):
                    tile = tf.schedule((x, tf.empty(Tensor[(2, 3), "f32", ((2, 3), (8, 1)), "smem"], buffers=2)), op=T.copy())
                    out = tf.schedule((tile, out), op=T.copy())
                return out

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=96{{[,)]}}


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class AlignedStages:
    @func
    def gemm(x: Tensor[(3, 8), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _lane:
                out = tf.zeros(Tensor[(3, 8), "bf16"])
                for k in range(2):
                    tile = tf.schedule(
                        (x, tf.empty(Tensor[(3, 8), "bf16", "smem"], buffers=2)),
                        op=T.copy_async_tensor(),
                    )
                    out = tf.schedule((tile, out), op=T.copy())
                return out
