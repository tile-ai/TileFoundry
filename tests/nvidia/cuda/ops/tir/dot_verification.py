# RUN: roundtrip %s:DotAcceptsEqualRuns0
# RUN: roundtrip %s:DotAcceptsMixedDtypes0
# RUN: not as_script %s:DotRefusesGmemWorkspace0 2>&1 | filecheck %s --check-prefix=REFUSED2
# RUN: not as_script %s:DotRefusesLengthMismatch0 2>&1 | filecheck %s --check-prefix=REFUSED3
# RUN: not as_script %s:DotRefusesUnshardedBlockLhs0 2>&1 | filecheck %s --check-prefix=REFUSED4
# RUN: not as_script %s:DotRefusesWideDestination0 2>&1 | filecheck %s --check-prefix=REFUSED5

# REFUSED2: {{^}}VerifyError:
# REFUSED2: {{workspace: gmem does not match smem}}
# REFUSED3: {{^}}VerifyError:
# REFUSED3: {{contract over different lengths}}
# REFUSED4: {{^}}VerifyError:
# REFUSED4: {{must carry a ShardLayout}}
# REFUSED5: {{^}}VerifyError:
# REFUSED5: {{must be one cell}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotAcceptsEqualRuns0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "f32", "rmem"],
        a1: Tensor[(8,), "f32", "rmem"],
        a2: Tensor[(1,), "f32", "rmem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotAcceptsMixedDtypes0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "bf16", "rmem"],
        a1: Tensor[(8,), "f32", "rmem"],
        a2: Tensor[(1,), "f32", "rmem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotRefusesGmemWorkspace0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (8,),
            "f32",
            ShardLayout(
                layout=Layout((8,), (1,)),
                attrs=(V(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (8,),
            "f32",
            ShardLayout(
                layout=Layout((8,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (1,),
            "f32",
            ShardLayout(
                layout=Layout((1,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a3: Tensor[
            (4,),
            "f32",
            ShardLayout(
                layout=Layout((4,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
        ],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2, a3)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotRefusesLengthMismatch0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "f32", "rmem"],
        a1: Tensor[(4,), "f32", "rmem"],
        a2: Tensor[(1,), "f32", "rmem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotRefusesUnshardedBlockLhs0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "f32", "rmem"],
        a1: Tensor[(8,), "f32", "rmem"],
        a2: Tensor[(1,), "f32", "rmem"],
        a3: Tensor[(4,), "f32", "smem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2, a3)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class DotRefusesWideDestination0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[(8,), "f32", "rmem"],
        a1: Tensor[(8,), "f32", "rmem"],
        a2: Tensor[(4,), "f32", "rmem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.dot(a0, a1, a2)
        return
