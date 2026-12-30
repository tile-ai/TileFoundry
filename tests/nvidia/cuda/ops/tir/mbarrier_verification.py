# RUN: roundtrip %s:ExpectTxAcceptsPositiveBytes
# RUN: not as_script %s:ExpectTxRefusesZeroBytes 2>&1 | filecheck %s --check-prefix=REFUSED1
# RUN: not as_script %s:ExpectTxRefusesNegativeBytes 2>&1 | filecheck %s --check-prefix=REFUSED2
# RUN: roundtrip %s:MbarrierInitAcceptsSharedBarrier
# RUN: not as_script %s:MbarrierInitRefusesZeroCount 2>&1 | filecheck %s --check-prefix=REFUSED4
# RUN: not as_script %s:MbarrierInitRefusesNegativeCount 2>&1 | filecheck %s --check-prefix=REFUSED5
# RUN: roundtrip %s:MbarrierInvalidateAcceptsSharedBarrier
# RUN: not as_script %s:MbarrierRefusesGmemBarrierArriveExpectTx 2>&1 | filecheck %s --check-prefix=REFUSED7
# RUN: not as_script %s:MbarrierRefusesGmemBarrierInit 2>&1 | filecheck %s --check-prefix=REFUSED8
# RUN: not as_script %s:MbarrierRefusesGmemBarrierInvalidate 2>&1 | filecheck %s --check-prefix=REFUSED9
# RUN: not as_script %s:MbarrierRefusesGmemBarrierWaitParity 2>&1 | filecheck %s --check-prefix=REFUSED10
# RUN: roundtrip %s:WaitParityAcceptsIntegerZero
# RUN: roundtrip %s:WaitParityAcceptsIntegerOne
# RUN: roundtrip %s:WaitParityAcceptsBooleanTrue
# RUN: roundtrip %s:WaitParityAcceptsSharedBarrier
# RUN: not as_script %s:WaitParityRefusesFloatPhase 2>&1 | filecheck %s --check-prefix=REFUSED15
# RUN: not as_script %s:WaitParityRefusesNegativePhase 2>&1 | filecheck %s --check-prefix=REFUSED16
# RUN: not as_script %s:WaitParityRefusesPhaseTwo 2>&1 | filecheck %s --check-prefix=REFUSED17
# RUN: not as_script %s:WaitParityRefusesIntegerComputedAtRunTime 2>&1 | filecheck %s --check-prefix=REFUSED18

# REFUSED1: {{^}}VerifyError:
# REFUSED1: {{tx_bytes: could not satisfy tx_bytes > 0}}
# REFUSED2: {{^}}VerifyError:
# REFUSED2: {{tx_bytes: could not satisfy tx_bytes > 0}}
# REFUSED4: {{^}}VerifyError:
# REFUSED4: {{arrive_count: could not satisfy arrive_count > 0}}
# REFUSED5: {{^}}VerifyError:
# REFUSED5: {{arrive_count: could not satisfy arrive_count > 0}}
# REFUSED7: {{^}}VerifyError:
# REFUSED7: {{barrier: gmem does not match smem}}
# REFUSED8: {{^}}VerifyError:
# REFUSED8: {{barrier: gmem does not match smem}}
# REFUSED9: {{^}}VerifyError:
# REFUSED9: {{barrier: gmem does not match smem}}
# REFUSED10: {{^}}VerifyError:
# REFUSED10: {{barrier: gmem does not match smem}}
# REFUSED15: {{^}}VerifyError:
# REFUSED15: {{phase is 0 or 1, got 1.0}}
# REFUSED16: {{^}}VerifyError:
# REFUSED16: {{phase is 0 or 1, got -1}}
# REFUSED17: {{^}}VerifyError:
# REFUSED17: {{phase is 0 or 1, got 2}}
# REFUSED18: {{^}}VerifyError:
# REFUSED18: {{must be a bool}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ExpectTxAcceptsPositiveBytes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=4096)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ExpectTxRefusesZeroBytes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ExpectTxRefusesNegativeBytes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=-16)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitAcceptsSharedBarrier:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitRefusesZeroCount:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitRefusesNegativeCount:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=-1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInvalidateAcceptsSharedBarrier:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_invalidate(a0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierArriveExpectTx:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=16)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierInit:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierInvalidate:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_invalidate(a0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierWaitParity:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"], a1: Tensor[(), "bool", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsIntegerZero:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsIntegerOne:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsBooleanTrue:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, True)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsSharedBarrier:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"], a1: Tensor[(), "bool", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesFloatPhase:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 1.0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesNegativePhase:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, -1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesPhaseTwo:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 2)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesIntegerComputedAtRunTime:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"], a1: Tensor[(), "i32", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return
