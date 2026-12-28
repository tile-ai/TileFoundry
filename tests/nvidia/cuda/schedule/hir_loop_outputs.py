# RUN: tilefoundry analyze %s:LoopOutputs %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:LoopOutputs %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 8

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:LoopOutputs %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace
# RUN: as_script %t.lowered.py > %t.reprinted.py
# RUN: diff %t.lowered.py %t.reprinted.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STORAGE

# STORAGE: T.{{(tensor_view|alloc_tensor)}}(

# GUARD:    @prim_func(target={{.*}}, output_count=3)
# GUARD-NEXT:    def gemm(

"""Write three output buffers explicitly and reuse an induction name."""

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
                scratch = tf.empty(Tensor[(2, 4), "bf16"])
                scratch = tf.schedule((x, scratch), op=T.copy())
                for row in range(2):
                    temporary = tf.zeros(Tensor[(2, 4), "bf16"])
                    landing = tf.empty(Tensor[(1, 4), "bf16", Layout((1, 4), (4, 1)), "smem"])
                    with threads[0:1] as _writer:
                        update = tf.schedule((x[row : row + 1, :], landing), op=T.copy_async())
                    temporary = tf.insert_slice(temporary, update, (row, 0))
                    scratch = tf.schedule((temporary, scratch), op=T.copy())
                third = tf.empty(Tensor[(2, 4), "bf16"])
                third = tf.schedule((direct, third), op=T.copy())
                return direct, scratch, third

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=8{{[,)]}}
