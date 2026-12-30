# RUN: not as_script %s:DifferentOperandMeshes 2>&1 | filecheck %s --check-prefix=MESH
# RUN: not as_script %s:ReduceRefusesNonfloatDtype0 2>&1 | filecheck %s --check-prefix=REFUSED0
# RUN: not as_script %s:ReduceRefusesSwizzledSource0 2>&1 | filecheck %s --check-prefix=REFUSED1
# RUN: not as_script %s:WorkspaceHoldsSlotPerWarpFewerSlotsThanWarps0 2>&1 | filecheck %s --check-prefix=REFUSED2
# RUN: not as_script %s:WorkspaceHoldsSlotPerWarpNotRankOne0 2>&1 | filecheck %s --check-prefix=REFUSED3
# RUN: not as_script %s:WorkspaceHoldsSlotPerWarpOutsideSharedMemory0 2>&1 | filecheck %s --check-prefix=REFUSED4
# RUN: not as_script %s:WorkspaceHoldsSlotPerWarpSourceNotATensor0 2>&1 | filecheck %s --check-prefix=REFUSED5
# RUN: roundtrip %s:WorkspaceHoldsSlotPerWarpSplitAxis0WiderWorkspace0
# RUN: roundtrip %s:WorkspaceHoldsSlotPerWarpSplitAxis10
# RUN: not as_script %s:WorkspaceHoldsSlotPerWarpWorkspaceNotATensor0 2>&1 | filecheck %s --check-prefix=REFUSED8

# MESH: {{^}}VerifyError: T.reduce
# MESH: does not match *mesh_shape

# REFUSED0: {{^}}VerifyError:
# REFUSED0: {{could not satisfy src_dtype in [{]f32, f16, bf16[}]}}
# REFUSED1: {{^}}VerifyError:
# REFUSED1: {{does not match Layout\(\(\*_\,\), \(\*_\,\)\)}}
# REFUSED2: {{^}}VerifyError:
# REFUSED2: {{workspace \(2,\) must be rank-1 with at least 4 slots}}
# REFUSED3: {{^}}VerifyError:
# REFUSED3: {{workspace \(2, 2\) must be rank-1}}
# REFUSED4: {{^}}VerifyError:
# REFUSED4: {{workspace: rmem does not match smem}}
# REFUSED5: {{^}}VerifyError:
# REFUSED5: {{src: Tuple\[\(\)\] does not match Tensor\(dtype=src_dtype}}
# REFUSED8: {{^}}VerifyError:
# REFUSED8: {{workspace: Tuple\[\(\)\] does not match Tensor\(storage=smem}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ReduceRefusesNonfloatDtype0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (8,),
            "fp8e4m3",
            ShardLayout(
                layout=Layout((8,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1,),
            "f32",
            ShardLayout(
                layout=Layout((1,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.reduce(a0, a1, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class ReduceRefusesSwizzledSource0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (8,),
            "f32",
            ShardLayout(
                layout=ComposedLayout(
                    inner=Swizzle(2, 2, 2),
                    offset=0,
                    outer=Layout((8,), (1,)),
                ),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1,),
            "f32",
            ShardLayout(
                layout=Layout((1,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.reduce(a0, a1, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpFewerSlotsThanWarps0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (128, 8),
            "f32",
            ShardLayout(
                layout=Layout((128, 8), (8, 1)),
                attrs=(S(0),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1, 8),
            "f32",
            ShardLayout(
                layout=Layout((1, 8), (0, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (2,),
            "f32",
            ShardLayout(
                layout=Layout((2,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "smem",
        ],
    ):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpNotRankOne0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (128, 8),
            "f32",
            ShardLayout(
                layout=Layout((128, 8), (8, 1)),
                attrs=(S(0),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1, 8),
            "f32",
            ShardLayout(
                layout=Layout((1, 8), (0, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (2, 2),
            "f32",
            ShardLayout(
                layout=Layout((2, 2), (2, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "smem",
        ],
    ):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpOutsideSharedMemory0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (8,),
            "f32",
            ShardLayout(
                layout=Layout((8,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1,),
            "f32",
            ShardLayout(
                layout=Layout((1,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (4,),
            "f32",
            ShardLayout(
                layout=Layout((4,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
            "rmem",
        ],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpSourceNotATensor0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tuple[()],
        a1: Tensor[
            (1, 8),
            "f32",
            ShardLayout(
                layout=Layout((1, 8), (0, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (4,),
            "f32",
            ShardLayout(
                layout=Layout((4,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "smem",
        ],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpSplitAxis0WiderWorkspace0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (128, 8),
            "f32",
            ShardLayout(
                layout=Layout((128, 8), (8, 1)),
                attrs=(S(0),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1, 8),
            "f32",
            ShardLayout(
                layout=Layout((1, 8), (0, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (128,),
            "f32",
            ShardLayout(
                layout=Layout((128,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "smem",
        ],
    ):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpSplitAxis10:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (8, 128),
            "f32",
            ShardLayout(
                layout=Layout((8, 128), (128, 1)),
                attrs=(S(1),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (8, 1),
            "f32",
            ShardLayout(
                layout=Layout((8, 1), (1, 0)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tensor[
            (4,),
            "f32",
            ShardLayout(
                layout=Layout((4,), (1,)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "smem",
        ],
    ):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(1,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class WorkspaceHoldsSlotPerWarpWorkspaceNotATensor0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        a0: Tensor[
            (128, 8),
            "f32",
            ShardLayout(
                layout=Layout((128, 8), (8, 1)),
                attrs=(S(0),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a1: Tensor[
            (1, 8),
            "f32",
            ShardLayout(
                layout=Layout((1, 8), (0, 1)),
                attrs=(B(),),
                mesh=Mesh((Topology("thread", 128),), layout=(128,), names=("t",)),
            ),
            "rmem",
        ],
        a2: Tuple[()],
    ):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            T.reduce(a0, a1, a2, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
        return


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class DifferentOperandMeshes:
    threads = Mesh((Topology("thread", 32),), layout=(32,), names=("t",))
    warp_lanes = Mesh((Topology("thread", 32),), layout=(4, 8), names=("w", "t"))

    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run(
        source: Tensor[(8,), "f32", ShardLayout(Layout((8,), (1,)), (V(),), threads), "rmem"],
        dest: Tensor[(1,), "f32", ShardLayout(Layout((1,), (1,)), (V(),), warp_lanes), "rmem"],
    ):
        with threads:
            T.reduce(source, dest, axes=(0,), keepdim=True, kind=ReduceKind.MEAN)
