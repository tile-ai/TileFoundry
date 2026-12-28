# RUN: analyze %s:MeshZerosSubmesh --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:MeshZerosSubmesh --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 128

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with [[MESH0]][:16] as scope_1:
# SYNC0:                    with Mesh(
# SYNC0:                        (Topology("thread", 32),), layout=((1,), (1,)), names=("writer",)
# SYNC0:                    ) as threads:
# SYNC0:                        T.fill({{.*}}

"""Fill shared storage only in the submesh containing its zeros operation."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class MeshZerosSubmesh:
    @func
    def gemm(x: Tensor[(32,), "f32"]) -> Tensor[(32,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:16] as _half:
                    tile = tf.zeros(Tensor[(32,), "f32", Layout((32,), (1,)), "smem"])
                return tf.schedule((tile, tf.empty(Tensor[(32,), "f32"])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=128{{[,)]}}
