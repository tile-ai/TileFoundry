# RUN: analyze %s:MeshViews --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:MeshViews --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.rmem_peaks keys = ["thread@0:32#0", "thread@0:32#1", "thread@0:32#2"]
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 256
# SCHEDULE: details.rmem_peaks["thread@0:32#1"] = 256
# SCHEDULE: details.rmem_peaks["thread@0:32#2"] = 256
# SCHEDULE: details.smem_peak = null

"""Materialize captured slice, sharded bitcast and transpose in their consumer."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class MeshViews:
    @func
    def gemm(x: Tensor[(4, 8), "f32"]) -> Tensor[(8, 4), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8), names=("row", "col")) as producer:
                held = tf.schedule(
                    (x, tf.empty(Tensor[(4, 8), "f32", ((4 @ producer.row, 8 @ producer.col), (8, 1)), "rmem"])),
                    op=T.copy(),
                )
                sliced = held[:, :]
                recast = tf.bitcast(sliced, ((4 @ producer.row, 8 @ producer.col), (8, 1)))
                transposed = tf.transpose(recast, perm=(1, 0))
            with Mesh(("thread",), layout=(4, 8), names=("row", "col")) as _reader:
                mixed = sliced + recast
                moved = tf.transpose(mixed, perm=(1, 0))
            with Mesh(("thread",), layout=(8, 4), names=("row", "col")) as _consumer:
                output = tf.zeros(Tensor[(8, 4), "f32"])
                result = transposed + moved
                return tf.insert_slice(output, result, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
