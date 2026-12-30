# REQUIRES: sm89
# RUN: roundtrip %s:RowsAhead
# RUN: execute %s:RowsAhead %s:ReferenceRowsAhead
# RUN: tilefoundry schedule finalize %s:RowsAhead %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC3 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC3-NOT:{{.*}}T.cp_async_wait({{.*}}
# SYNC3:    def rows({{.*}}
# SYNC3:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC3:            with Mesh(("thread",), layout=(32,), names=("lane",)) as scope:
# SYNC3:                for i in range(0, 4, 1):
# SYNC3:                    T.cp_async_wait(n=1)
# SYNC3-NOT:{{.*}}T.cp_async_wait({{.*}}

"""RowsAhead staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class RowsAhead:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceRowsAhead:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x
