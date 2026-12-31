# REQUIRES: sm89
# RUN: roundtrip %s:Sm89OneThreadCpAsync
# RUN: execute %s:Sm89OneThreadCpAsync %s:ReferenceOneThreadCpAsync
# RUN: tilefoundry schedule finalize %s:OneThreadCpAsync %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*}}T.sync({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:    def gemm({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                with [[MESH0]][:1] as scope_1:
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                    T.copy_async({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{.*T\.sync\(.*}}
# SYNC0-NOT:{{.*}}T.sync({{.*}}

"""One thread lands a row through cp.async and reads it back.

The thread's own program order needs no barrier, but its read still waits for
the group: a cp.async write is visible to the issuing thread only once the wait
returns.
"""

from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class OneThreadCpAsync:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(8,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:1] as _writer:
                    stage = tf.empty(Tensor[(8,), "f32", (8,), "smem"])
                    landed = tf.schedule((x, stage), op=T.copy_async())
                    return tf.schedule((landed, tf.empty(Tensor[(8,), "f32"])), op=T.copy())


Sm89OneThreadCpAsync = _replace_target(OneThreadCpAsync, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceOneThreadCpAsync:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x
