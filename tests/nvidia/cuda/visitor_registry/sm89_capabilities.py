# RUN: not as_script %s:ExpectTx 2>&1 | filecheck %s --check-prefix=EXPECT
# RUN: not as_script %s:WaitParity 2>&1 | filecheck %s --check-prefix=WAIT
# RUN: not as_script %s:Bulk 2>&1 | filecheck %s --check-prefix=BULK
# EXPECT: needs mbarrier.expect_tx, which nvidia.rtx_6000_ada does not list
# WAIT: needs mbarrier.try_wait, which nvidia.rtx_6000_ada does not list
# RUN: not as_script %s:SelectedWgmma 2>&1 | filecheck %s --check-prefix=WGMMA
# RUN: not tilefoundry schedule finalize %s:OpenWgmma %t.finalized.py 2>&1 | filecheck %s --check-prefix=WGMMA
# WGMMA: needs wgmma.mma_async, which nvidia.rtx_6000_ada does not list
# BULK: needs cp.async.bulk, which nvidia.rtx_6000_ada does not list

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

SM89 = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="run", target=SM89, topologies=(Topology("thread", 32),))
class ExpectTx:
    @prim_func(target=SM89)
    def run(bar: Tensor[(1,), "i64", None, "smem"]):
        with Mesh(("thread",), layout=(32,)) as _t:
            T.mbarrier_arrive_expect_tx(bar, tx_bytes=16)


@module(entry="run", target=SM89, topologies=(Topology("thread", 32),))
class WaitParity:
    @prim_func(target=SM89)
    def run(bar: Tensor[(1,), "i64", None, "smem"]):
        with Mesh(("thread",), layout=(32,)) as _t:
            T.mbarrier_wait_parity(bar, 0)


@module(entry="run", target=SM89, topologies=(Topology("thread", 32),))
class Bulk:
    @prim_func(target=SM89)
    def run(a: Tensor[(32,), "f32"], s: Tensor[(32,), "f32", None, "smem"], bar: Tensor[(1,), "i64", None, "smem"]):
        with Mesh(("thread",), layout=(32,)) as _t:
            T.copy_async_bulk(a, s, bar)


_WGMMA_MESH = Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4"))
_ACC = ShardLayout(Layout((4, 2, 8, 2, 4, 2), (16, 8, 1, 512, 128, 64)), (S(0), S(2), S(4)), _WGMMA_MESH)
_LHS = Layout(((8, 8), (2, 8)), ((128, 8), (64, 1)))
_RHS = Layout(((2, 8), (2, 8)), ((64, 1), (128, 8)))


@module(entry="run", target=SM89, topologies=(Topology("thread", 128),))
class SelectedWgmma:
    @prim_func(target=SM89)
    def run(
        acc: Tensor[(64, 16), "f32", _ACC, "rmem"],
        lhs: Tensor[(64, 16), "bf16", _LHS, "smem"],
        rhs: Tensor[(16, 16), "bf16", _RHS, "smem"],
    ):
        with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")):
            T.tiled_mma(acc, lhs, rhs, atom=T.cuda.sm90.Wgmma(
                n=16, dtype="bf16", form=T.cuda.sm90.Form.SS,
                a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K,
            ))


@module(entry="run", target=SM89, topologies=(Topology("thread", 128),))
class OpenWgmma:
    @func
    def run(
        acc: Tensor[(64, 16), "f32", _ACC, "rmem"],
        lhs: Tensor[(64, 16), "bf16", _LHS, "smem"],
        rhs: Tensor[(16, 16), "bf16", _RHS, "smem"],
    ):
        with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")):
            return tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma))
