# RUN: tilefoundry analyze %s:CtaSubmeshThreadScope %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:CtaSubmeshThreadScope %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 512
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:CtaSubmeshThreadScope %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

"""A thread scope inside a CTA submesh retains the same thread positions."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 4), Topology("thread", 128)))
class CtaSubmeshThreadScope:
    @func
    def gemm(x: Tensor[(4, 32), "f32"]) -> Tensor[(4, 32), "f32"]:
        with Mesh(("cta",), layout=(2, 2), names=("b", "c")) as cta:
            with cta[:1, :1] as _part:
                with Mesh(("thread",), layout=(4, 32), names=("w", "t")) as threads:
                    held = tf.schedule((x, tf.empty(Tensor[(4, 32), "f32", (4 @ threads.w, 32 @ threads.t), "rmem"])), op=T.copy())
                    return tf.schedule((held, tf.empty(Tensor[(4, 32), "f32"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
