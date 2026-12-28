# RUN: verify %s:ExpectTxAcceptsPositiveBytes0
# RUN: not verify %s:ExpectTxRefusesNonpositiveBytes00 2>&1 | filecheck %s --check-prefix=REFUSED1
# RUN: not verify %s:ExpectTxRefusesNonpositiveBytes160 2>&1 | filecheck %s --check-prefix=REFUSED2
# RUN: verify %s:MbarrierInitAcceptsSharedBarrier0
# RUN: not verify %s:MbarrierInitRefusesNonpositiveCount00 2>&1 | filecheck %s --check-prefix=REFUSED4
# RUN: not verify %s:MbarrierInitRefusesNonpositiveCount10 2>&1 | filecheck %s --check-prefix=REFUSED5
# RUN: verify %s:MbarrierInvalidateAcceptsSharedBarrier0
# RUN: not verify %s:MbarrierRefusesGmemBarrierArriveExpectTx0 2>&1 | filecheck %s --check-prefix=REFUSED7
# RUN: not verify %s:MbarrierRefusesGmemBarrierInit0 2>&1 | filecheck %s --check-prefix=REFUSED8
# RUN: not verify %s:MbarrierRefusesGmemBarrierInvalidate0 2>&1 | filecheck %s --check-prefix=REFUSED9
# RUN: not verify %s:MbarrierRefusesGmemBarrierWaitParity0 2>&1 | filecheck %s --check-prefix=REFUSED10
# RUN: verify %s:WaitParityAcceptsConstantParity0Type00
# RUN: verify %s:WaitParityAcceptsConstantParity1Type10
# RUN: verify %s:WaitParityAcceptsConstantParityTrueType20
# RUN: verify %s:WaitParityAcceptsSharedBarrier0
# RUN: not verify %s:WaitParityRefusesConstantOutsideParity10Type20 2>&1 | filecheck %s --check-prefix=REFUSED15
# RUN: not verify %s:WaitParityRefusesConstantOutsideParity1Type10 2>&1 | filecheck %s --check-prefix=REFUSED16
# RUN: not verify %s:WaitParityRefusesConstantOutsideParity2Type00 2>&1 | filecheck %s --check-prefix=REFUSED17
# RUN: not verify %s:WaitParityRefusesIntegerComputedAtRunTime0 2>&1 | filecheck %s --check-prefix=REFUSED18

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
class ExpectTxAcceptsPositiveBytes0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=4096)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ExpectTxRefusesNonpositiveBytes00:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ExpectTxRefusesNonpositiveBytes160:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=-16)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitAcceptsSharedBarrier0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitRefusesNonpositiveCount00:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInitRefusesNonpositiveCount10:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=-1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierInvalidateAcceptsSharedBarrier0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_invalidate(a0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierArriveExpectTx0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_arrive_expect_tx(a0, tx_bytes=16)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierInit0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_init(a0, arrive_count=1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierInvalidate0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_invalidate(a0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class MbarrierRefusesGmemBarrierWaitParity0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64"], a1: Tensor[(), "bool", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsConstantParity0Type00:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsConstantParity1Type10:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsConstantParityTrueType20:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, True)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityAcceptsSharedBarrier0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"], a1: Tensor[(), "bool", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesConstantOutsideParity10Type20:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 1.0)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesConstantOutsideParity1Type10:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, -1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesConstantOutsideParity2Type00:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, 2)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WaitParityRefusesIntegerComputedAtRunTime0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(a0: Tensor[(1,), "i64", "smem"], a1: Tensor[(), "i32", "rmem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.mbarrier_wait_parity(a0, a1)
        return
