# RUN: roundtrip %s:FactoredAxis1
# RUN: emit %s:FactoredAxis1 | filecheck %s --check-prefix=MODES0
# RUN: emit %s:FactoredAxis0 | filecheck %s --check-prefix=MODES1
# RUN: emit %s:FactoredNegativeDuplicateAxes | filecheck %s --check-prefix=MODES2
# RUN: emit %s:CanonicalSplitReduceTrailing | filecheck %s --check-prefix=MODES3
# RUN: emit %s:CanonicalSplitReduceSplitAxis | filecheck %s --check-prefix=MODES4
# RUN: emit %s:NegativeAxisUnfactored | filecheck %s --check-prefix=MODES5
# RUN: emit %s:PlainNestedModes | filecheck %s --check-prefix=MODES6
# RUN: emit %s:PlainPartiallyNestedModes | filecheck %s --check-prefix=MODES7
# RUN: emit %s:VaryingOnlyMaterialisesPlainNested | filecheck %s --check-prefix=MODES9
# RUN: emit %s:EmptyAxes | filecheck %s --check-prefix=MODES10
# RUN: emit %s:PartialFullBroadcastSmemFlattened | filecheck %s --check-prefix=MODES14
# RUN: emit %s:TrailingUnitModes | filecheck %s --check-prefix=MODES15
# RUN: emit %s:LeadingUnitModes | filecheck %s --check-prefix=MODES16
# RUN: emit %s:OmittedUnitTrailingMode | filecheck %s --check-prefix=MODES17
# RUN: emit %s:RankZeroEmptyAxes | filecheck %s --check-prefix=MODES18
# RUN: not emit %s:AxisAboveRank 2>&1 | filecheck %s --check-prefix=AXES0
# RUN: not emit %s:AxisBelowRank 2>&1 | filecheck %s --check-prefix=AXES1
# RUN: not emit %s:ScalarNonemptyAxes 2>&1 | filecheck %s --check-prefix=AXES2

# MODES0: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<3>, cute::Int<4>, cute::Int<5>>>(
# MODES0: tilefoundry::ops::reduce<tilefoundry::primitive::max_op, cute::tuple<cute::Int<3>, cute::Int<4>, cute::Int<5>>>(
# MODES1: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<0>, cute::Int<1>, cute::Int<2>>>(
# MODES2: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<3>, cute::Int<4>, cute::Int<5>>>(
# MODES3: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<2>>>(
# MODES4: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<0>, cute::Int<1>>>(
# MODES5: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<1>>>(
# MODES6: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<1>>>(
# MODES7: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<2>, cute::Int<3>>>(
# MODES9: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<1>>>(
# MODES10: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<>>(
# MODES10: tilefoundry::ops::reduce<tilefoundry::primitive::max_op, cute::tuple<>>(
# MODES14: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<2>, cute::Int<3>>>(
# MODES15: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<3>, cute::Int<4>, cute::Int<5>>>(
# MODES16: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<1>, cute::Int<2>, cute::Int<3>>>(
# MODES17: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<>>(
# MODES18: tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<>>(
# AXES0: {{^}}ValueError: Reduce axes {{.*}} exceed source rank 2{{$}}
# AXES1: {{^}}ValueError: Reduce axes {{.*}} exceed source rank 2{{$}}
# AXES2: {{^}}ValueError: Reduce axes {{.*}} exceed source rank 0{{$}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class FactoredAxis1:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("d0", "d1", "d2")) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 64),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 8, 4 @ mesh.d2, 2), (16, 8, 1, 512, 128, 64)),
                    "rmem",
                ]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 1),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 1, 1, 1), (16, 8, 1, 0, 0, 0)),
                    "rmem",
                ]
            )
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.MAX)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class FactoredAxis0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("d0", "d1", "d2")) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 64),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 8, 4 @ mesh.d2, 2), (16, 8, 1, 512, 128, 64)),
                    "rmem",
                ]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[
                    (1, 64), "f32", ((1, 1, 1, 8, 4 @ mesh.d2, 2), (0, 0, 0, 512, 128, 64)), "rmem"
                ]
            )
            T.reduce(source, dest, axes=(0,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class FactoredNegativeDuplicateAxes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("d0", "d1", "d2")) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 64),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 8, 4 @ mesh.d2, 2), (16, 8, 1, 512, 128, 64)),
                    "rmem",
                ]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 1),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 1, 1, 1), (16, 8, 1, 0, 0, 0)),
                    "rmem",
                ]
            )
            T.reduce(source, dest, axes=(-1, 1), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class CanonicalSplitReduceTrailing:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(tensor_type=Tensor[(64, 8), "f32", (32 @ mesh.t, 2, 8), "rmem"])
            dest = T.alloc_tensor(tensor_type=Tensor[(64, 1), "f32", (32 @ mesh.t, 2, 1), "rmem"])
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class CanonicalSplitReduceSplitAxis:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(tensor_type=Tensor[(64, 8), "f32", (32 @ mesh.t, 2, 8), "rmem"])
            dest = T.alloc_tensor(
                tensor_type=Tensor[(1, 8), "f32", ((1, 8), (0, 1)) @ mesh, "rmem"]
            )
            T.reduce(source, dest, axes=(0,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class NegativeAxisUnfactored:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[(8, 128), "f32", ((8, 128 @ mesh.t), (128, 1)), "rmem"]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[(8, 1), "f32", ((8, 1), (1, 0)) @ mesh, "rmem"]
            )
            T.reduce(source, dest, axes=(-1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class PlainNestedModes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run(
        source: Tensor[(8, 64), "f32", Layout(((4, 2), (8, 8)), ((128, 64), (8, 1)))],
        dest: Tensor[(8, 1), "f32"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host(
        source: Tensor[(8, 64), "f32", Layout(((4, 2), (8, 8)), ((128, 64), (8, 1)))],
        dest: Tensor[(8, 1), "f32"],
    ):
        launch(run, source, dest, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class PlainPartiallyNestedModes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run(
        source: Tensor[
            (64, 64), "f32", Layout((4, (2, 8), (8, 4), 2), (1024, (512, 64), (8, 2), 1))
        ],
        dest: Tensor[(64, 1), "f32"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            T.reduce(source, dest, axes=(-1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host(
        source: Tensor[
            (64, 64), "f32", Layout((4, (2, 8), (8, 4), 2), (1024, (512, 64), (8, 2), 1))
        ],
        dest: Tensor[(64, 1), "f32"],
    ):
        launch(run, source, dest, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class VaryingOnlyMaterialisesPlainNested:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run(
        source: Tensor[
            (8, 64),
            "f32",
            ShardLayout(
                layout=Layout(((4, 2), (8, 8)), ((128, 64), (8, 1))),
                attrs=(V(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
        ],
        dest: Tensor[(8, 1), "f32"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host(
        source: Tensor[
            (8, 64),
            "f32",
            ShardLayout(
                layout=Layout(((4, 2), (8, 8)), ((128, 64), (8, 1))),
                attrs=(V(),),
                mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
            ),
        ],
        dest: Tensor[(8, 1), "f32"],
    ):
        launch(run, source, dest, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class EmptyAxes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[(8, 128), "f32", ((8, 128 @ mesh.t), (128, 1)), "rmem"]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[(8, 128), "f32", ((8, 128 @ mesh.t), (128, 1)), "rmem"]
            )
            T.reduce(source, dest, axes=(), keepdim=True, kind=ReduceKind.SUM)
            T.reduce(source, dest, axes=(), keepdim=True, kind=ReduceKind.MAX)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class PartialFullBroadcastSmemFlattened:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[
                    (8, 64),
                    "f32",
                    ShardLayout(
                        layout=Layout(((4, 2), (8, 8)), ((128, 64), (8, 1))),
                        attrs=(P("sum"),),
                        mesh=mesh,
                    ),
                    "smem",
                ]
            )
            dest = T.alloc_tensor(tensor_type=Tensor[(8, 1), "f32", "smem"])
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class TrailingUnitModes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("d0", "d1", "d2")) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[
                    (64, 1),
                    "f32",
                    ((4 @ mesh.d0, 2, 8 @ mesh.d1, 1, 1, 1), (16, 8, 1, 0, 0, 0)),
                    "rmem",
                ]
            )
            dest = T.alloc_tensor(tensor_type=Tensor[(64, 1), "f32", "rmem"])
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class LeadingUnitModes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[(1, 64), "f32", (1, 1, 32 @ mesh.t, 2), "rmem"]
            )
            dest = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class OmittedUnitTrailingMode:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(tensor_type=Tensor[(64, 1), "f32", (32 @ mesh.t, 2), "rmem"])
            dest = T.alloc_tensor(tensor_type=Tensor[(64, 1), "f32", "rmem"])
            T.reduce(source, dest, axes=(1,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class RankZeroEmptyAxes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(tensor_type=Tensor[(), "f32", "rmem"])
            dest = T.alloc_tensor(tensor_type=Tensor[(), "f32", "rmem"])
            T.reduce(source, dest, axes=(), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class AxisAboveRank:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[(8, 128), "f32", ((8, 128 @ mesh.t), (128, 1)), "rmem"]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[(8, 1), "f32", ((8, 1), (1, 0)) @ mesh, "rmem"]
            )
            T.reduce(source, dest, axes=(2,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class AxisBelowRank:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as mesh:
            source = T.alloc_tensor(
                tensor_type=Tensor[(8, 128), "f32", ((8, 128 @ mesh.t), (128, 1)), "rmem"]
            )
            dest = T.alloc_tensor(
                tensor_type=Tensor[(8, 1), "f32", ((8, 1), (1, 0)) @ mesh, "rmem"]
            )
            T.reduce(source, dest, axes=(-3,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 32),))
class ScalarNonemptyAxes:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as mesh:
            source = T.alloc_tensor(tensor_type=Tensor[(), "f32", "rmem"])
            dest = T.alloc_tensor(tensor_type=Tensor[(), "f32", "rmem"])
            T.reduce(source, dest, axes=(0,), keepdim=True, kind=ReduceKind.SUM)

    @prim_func(target=cpu.Target())
    def host():
        launch(run, grid=(1, 1, 1), block=(32, 1, 1))
