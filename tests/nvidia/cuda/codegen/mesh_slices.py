# RUN: roundtrip %s:StridedInner
# RUN: not emit %s:BackwardValue 2>&1 | filecheck %s --check-prefix=REFUSE0
# RUN: not emit %s:BackwardInCta1Value 2>&1 | filecheck %s --check-prefix=REFUSE1
# RUN: not emit %s:AcrossCtasValue 2>&1 | filecheck %s --check-prefix=REFUSE2
# RUN: not emit %s:BelowCta0Value 2>&1 | filecheck %s --check-prefix=REFUSE3
# RUN: not emit %s:BackwardFullValue 2>&1 | filecheck %s --check-prefix=BACK
# RUN: not emit %s:BackwardCtasValue 2>&1 | filecheck %s --check-prefix=BACK
# RUN: not emit %s:Thread128Value 2>&1 | filecheck %s --check-prefix=THREAD128
# RUN: not emit %s:NegativeThreadValue 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not emit %s:ReorderedValue 2>&1 | filecheck %s --check-prefix=REORDERED
# RUN: not emit %s:SymbolicCtas 2>&1 | filecheck %s --check-prefix=SYMBOLIC
# RUN: not emit %s:GappedThreads 2>&1 | filecheck %s --check-prefix=GAP
# RUN: not emit %s:GappedThreadsValue 2>&1 | filecheck %s --check-prefix=GAP
# RUN: not emit %s:MultiCtaHoles 2>&1 | filecheck %s --check-prefix=GAP
# RUN: not emit %s:MultiCtaHolesValue 2>&1 | filecheck %s --check-prefix=GAP
# RUN: not emit %s:Backward 2>&1 | filecheck %s --check-prefix=REFUSE0
# RUN: not emit %s:BackwardInCta1 2>&1 | filecheck %s --check-prefix=REFUSE1
# RUN: not emit %s:AcrossCtas 2>&1 | filecheck %s --check-prefix=REFUSE2
# RUN: not emit %s:BelowCta0 2>&1 | filecheck %s --check-prefix=REFUSE3
# RUN: emit %s:StridedInner | filecheck %s --check-prefix=OFFSET0
# RUN: emit %s:OneCtaThreads | filecheck %s --check-prefix=OFFSET1
# RUN: emit %s:WholeCtas | filecheck %s --check-prefix=OFFSET2
# RUN: emit %s:OneUnitAxisBack | filecheck %s --check-prefix=OFFSET3

# RUN: emit %s:OneTopology | filecheck %s --check-prefix=ONE
# RUN: emit %s:OneTopologyValue | filecheck %s --check-prefix=ONE_VALUE
# RUN: emit %s:InnerIdentity | filecheck %s --check-prefix=ONE
# RUN: emit %s:InnerIdentityValue | filecheck %s --check-prefix=ONE_VALUE
# RUN: emit %s:CtaOfOne | filecheck %s --check-prefix=CTA_ONE
# RUN: emit %s:CtaOfOneValue | filecheck %s --check-prefix=CTA_ONE_VALUE
# RUN: emit %s:OneUnitAxisBackFull | filecheck %s --check-prefix=BACK_ONE
# RUN: emit %s:OneUnitAxisBackValue | filecheck %s --check-prefix=BACK_ONE_VALUE
# RUN: emit %s:UnslicedValue | filecheck %s --check-prefix=UNSLICED
# RUN: emit %s:TwoTopologies | filecheck %s --check-prefix=TOPOLOGIES
# RUN: emit %s:TwoTopologiesValue | filecheck %s --check-prefix=TOPOLOGIES_VALUE
# RUN: emit %s:StridedInnerValue | filecheck %s --check-prefix=STRIDED_VALUE
# RUN: emit %s:OneCtaThreadsValue | filecheck %s --check-prefix=THREADS_VALUE
# RUN: emit %s:WholeCtasValue | filecheck %s --check-prefix=CTAS_VALUE
# RUN: emit %s:OneUnitAxisBackSlicedValue | filecheck %s --check-prefix=SLICED_BACK_VALUE
# RUN: not emit %s:BackwardFull 2>&1 | filecheck %s --check-prefix=BACK
# RUN: not emit %s:BackwardCtas 2>&1 | filecheck %s --check-prefix=BACK
# RUN: not emit %s:Thread128 2>&1 | filecheck %s --check-prefix=THREAD128
# RUN: not emit %s:NegativeThread 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not emit %s:Reordered 2>&1 | filecheck %s --check-prefix=REORDERED

# ONE: cute::ComposedLayout<cute::identity, cute::Int<64>, cute::Layout<cute::Shape<cute::Int<2>, cute::Int<32>>, cute::Stride<cute::Int<32>, cute::Int<1>>>>
# ONE_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<64>{}, cute::make_layout(cute::make_shape(cute::Int<2>{}, cute::Int<32>{}), cute::make_stride(cute::Int<32>{}, cute::Int<1>{})))
# CTA_ONE: cute::ComposedLayout<cute::identity, cute::Int<32>, cute::Layout<cute::Shape<cute::Shape<cute::Int<1>>, cute::Shape<cute::Int<2>, cute::Int<32>>>, cute::Stride<cute::Stride<cute::Int<0>>, cute::Stride<cute::Int<32>, cute::Int<1>>>>>
# CTA_ONE_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<32>{}, cute::make_layout(cute::make_shape(cute::make_shape(cute::Int<1>{}), cute::make_shape(cute::Int<2>{}, cute::Int<32>{})), cute::make_stride(cute::make_stride(cute::Int<0>{}), cute::make_stride(cute::Int<32>{}, cute::Int<1>{}))))
# BACK_ONE: cute::Layout<cute::Shape<cute::Int<1>, cute::Int<32>>, cute::Stride<cute::Int<-7>, cute::Int<1>>>
# BACK_ONE_VALUE: cute::make_layout(cute::make_shape(cute::Int<1>{}, cute::Int<32>{}), cute::make_stride(cute::Int<-7>{}, cute::Int<1>{}))
# UNSLICED-NOT: cute::make_composed_layout
# UNSLICED: tilefoundry::make_mesh_from_layout<tilefoundry::TopologyLevel::thread>(cute::make_layout(cute::make_shape(cute::Int<4>{}, cute::Int<32>{}), cute::make_stride(cute::Int<32>{}, cute::Int<1>{})))
# UNSLICED-NOT: cute::make_composed_layout
# TOPOLOGIES: tilefoundry::Mesh<cute::Layout<cute::Shape<cute::Shape<cute::Int<2>>, cute::Shape<cute::Int<4>, cute::Int<32>>>, cute::Stride<cute::Stride<cute::Int<128>>, cute::Stride<cute::Int<32>, cute::Int<1>>>>, tilefoundry::TopologyLevel::cta, tilefoundry::TopologyLevel::thread>
# TOPOLOGIES_VALUE: tilefoundry::make_mesh_from_layout<tilefoundry::TopologyLevel::cta, tilefoundry::TopologyLevel::thread>(cute::make_layout(cute::make_shape(cute::make_shape(cute::Int<2>{}), cute::make_shape(cute::Int<4>{}, cute::Int<32>{})), cute::make_stride(cute::make_stride(cute::Int<128>{}), cute::make_stride(cute::Int<32>{}, cute::Int<1>{}))))
# STRIDED_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<32>{}, cute::make_layout(cute::make_shape(cute::Int<1>{}), cute::make_stride(cute::Int<1>{})))
# THREADS_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<160>{},
# CTAS_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<128>{},
# SLICED_BACK_VALUE: cute::make_composed_layout(cute::identity{}, cute::Int<32>{}, cute::make_layout(cute::make_shape(cute::Int<1>{}, cute::Int<32>{}), cute::make_stride(cute::Int<-7>{}, cute::Int<1>{})))
# BACK: steps back by 1
# THREAD128: thread ids of this mesh run from 0 to 128, outside its units 0 to 127
# NEGATIVE: thread ids of this mesh run from -32 to -1, outside its units 0 to 127
# REORDERED: takes unit 1 of this mesh to 2
# SYMBOLIC: is not a static int
# GAP: the sliced mesh is not a contiguous thread interval

# REFUSE0: NotImplementedError: {{.*}}steps back by 1
# REFUSE1: NotImplementedError: {{.*}}steps back by 1
# REFUSE2: NotImplementedError: {{.*}}thread ids of this mesh run from 96 to 159, outside its units 0 to 127
# REFUSE3: NotImplementedError: {{.*}}cta ids of this mesh run from -1 to -1, outside its units 0 to 1
# OFFSET0: cute::ComposedLayout<cute::identity, cute::Int<32>,
# OFFSET1: cute::ComposedLayout<cute::identity, cute::Int<160>,
# OFFSET2: cute::ComposedLayout<cute::identity, cute::Int<128>,
# OFFSET3: cute::ComposedLayout<cute::identity, cute::Int<32>,

"""Units of a sliced mesh fill a tensor, one program per slice, each built by ``fill``.

The tensor's ``ShardLayout`` names the scope's own mesh, so its value reuses the mesh the
scope emits: each program reaches the CUDA mesh emission once, at the scope. Backward and
BackwardInCta1 step back from thread 63, AcrossCtas runs from thread 96 of CTA 0 into
CTA 1, BelowCta0 starts 32 threads before CTA 0, and StridedInner reaches thread 32
through an inner transform. OneCtaThreads and WholeCtas are read as stated, and so is
OneUnitAxisBack, whose axis of extent 1 carries a stride of -7 but never steps.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")


def fill(ctas, layout, tensor, attrs):
    """A program whose units of *layout* fill a tensor laid out as *tensor*, split by *attrs*.

    It launches *ctas* CTAs of 128 threads, or one block with no cta topology when None.
    """
    threads = Topology("thread", 128)
    topologies = (threads,) if ctas is None else (Topology("cta", ctas), threads)
    shape = tensor.shape
    grid = (1 if ctas is None else ctas, 1, 1)

    @module(topologies=topologies)
    class Device:
        units = Mesh(topologies, layout=layout)

        @prim_func(target=_CUDA)
        def run(out: Tensor[shape, "f32"]):
            with units:
                dst = T.tensor_view(T.ptr_of(out), layout=ShardLayout(tensor, attrs, units))
                T.fill(dst, 1.0)

    @module(entry="host", target=_CUDA)
    class Fill:
        device = Device

        @prim_func(target=cpu.Target())
        def host(out: Tensor[shape, "f32"]):
            launch(device.run, out, grid=grid, block=(128, 1, 1))

    return Fill


_RUN_OF_32 = Layout((32,), (1,))
_RUN_OF_64 = Layout((64,), (1,))

Backward = fill(None, ComposedLayout(None, 63, Layout((32,), (-1,))), _RUN_OF_32, (S(0),))
BackwardInCta1 = fill(
    2, ComposedLayout(None, 191, Layout(((1,), (32,)), ((128,), (-1,)))), _RUN_OF_32, (B(), S(0))
)
AcrossCtas = fill(
    2, ComposedLayout(None, 96, Layout(((1,), (64,)), ((128,), (1,)))), _RUN_OF_64, (B(), S(0))
)
BelowCta0 = fill(
    2, ComposedLayout(None, -32, Layout(((1,), (32,)), ((128,), (1,)))), _RUN_OF_32, (B(), S(0))
)
StridedInner = fill(
    None, ComposedLayout(Layout((128,), (2,)), 16, Layout((1,), (1,))), Layout((1,), (1,)), (S(0),)
)
OneCtaThreads = fill(
    2, ComposedLayout(None, 160, Layout(((1,), (64,)), ((128,), (1,)))), _RUN_OF_64, (B(), S(0))
)
WholeCtas = fill(
    4,
    ComposedLayout(None, 128, Layout(((2,), (128,)), ((128,), (1,)))),
    Layout((2, 128), (128, 1)),
    (S(0), S(1)),
)
OneUnitAxisBack = fill(
    None, ComposedLayout(None, 32, Layout((1, 32), (-7, 1))), _RUN_OF_32, (B(), S(0))
)


def alloc(ctas, layout, tensor, attrs):
    """Allocate a shard under its full mesh, forcing a separate mesh value for the shard."""
    threads = Topology("thread", 128)
    topologies = (threads,) if ctas is None else (Topology("cta", ctas), threads)
    full = (128,) if ctas is None else ((ctas,), (128,))
    grid = (1 if ctas is None else ctas, 1, 1)
    shape = tensor.shape

    @module(entry="host", target=_CUDA, topologies=topologies)
    class Allocation:
        parent = Mesh(topologies, layout=full)
        shard = Mesh(topologies, layout=layout)

        @prim_func(target=_CUDA, output_count=0)
        def device():
            with parent:
                local = T.alloc_tensor(tensor_type=Tensor[shape, "f32", ShardLayout(tensor, attrs, shard), "smem"])

        @prim_func(target=cpu.Target(), output_count=0)
        def host():
            launch(device, grid=grid, block=(128, 1, 1))

    return Allocation


_ONE_TOPOLOGY = ComposedLayout(None, 64, Layout((2, 32), (32, 1)))
_INNER_IDENTITY = ComposedLayout(Layout((128,), (1,)), 64, Layout((2, 32), (32, 1)))
_CTA_OF_ONE = ComposedLayout(None, 32, Layout(((1,), (2, 32)), ((0,), (32, 1))))
_BACK_EXTENT_ONE = Layout((1, 32), (-7, 1))

OneTopology = fill(None, _ONE_TOPOLOGY, _RUN_OF_64, (S(0), B()))
OneTopologyValue = alloc(None, _ONE_TOPOLOGY, _RUN_OF_64, (S(0), B()))
InnerIdentity = fill(None, _INNER_IDENTITY, _RUN_OF_64, (S(0), B()))
InnerIdentityValue = alloc(None, _INNER_IDENTITY, _RUN_OF_64, (S(0), B()))
CtaOfOne = fill(1, _CTA_OF_ONE, _RUN_OF_64, (B(), S(0), B()))
CtaOfOneValue = alloc(1, _CTA_OF_ONE, _RUN_OF_64, (B(), S(0), B()))
OneUnitAxisBackFull = fill(None, _BACK_EXTENT_ONE, _RUN_OF_32, (B(), S(0)))
OneUnitAxisBackValue = alloc(None, _BACK_EXTENT_ONE, _RUN_OF_32, (B(), S(0)))
UnslicedValue = alloc(None, Layout((4, 32), (32, 1)), Layout((4, 32)), (S(0), S(1)))
TwoTopologies = fill(2, Layout(((2,), (4, 32))), Layout((8, 32)), (S(0), S(0), S(1)))
TwoTopologiesValue = alloc(2, Layout(((2,), (4, 32))), Layout((8, 32)), (S(0), S(0), S(1)))

BackwardFull = fill(None, Layout((32,), (-1,)), _RUN_OF_32, (S(0),))
BackwardCtas = fill(2, Layout(((2,), (128,)), ((128,), (-1,))), _RUN_OF_32, (B(), B()))
Thread128 = fill(2, Layout(((1,), (2,)), ((128,), (128,))), _RUN_OF_32, (B(), B()))
NegativeThread = fill(None, ComposedLayout(None, -32, _RUN_OF_32), _RUN_OF_32, (S(0),))
Reordered = fill(None, ComposedLayout(Layout((2, 2), (1, 2)), 0, Layout((4,), (1,))), _RUN_OF_32, (S(0),))

StridedInnerValue = alloc(
    None, ComposedLayout(Layout((128,), (2,)), 16, Layout((1,), (1,))), Layout((1,), (1,)), (S(0),)
)
OneCtaThreadsValue = alloc(
    2, ComposedLayout(None, 160, Layout(((1,), (64,)), ((128,), (1,)))), _RUN_OF_64, (B(), S(0))
)
WholeCtasValue = alloc(
    4,
    ComposedLayout(None, 128, Layout(((2,), (128,)), ((128,), (1,)))),
    Layout((2, 128), (128, 1)),
    (S(0), S(1)),
)
OneUnitAxisBackSlicedValue = alloc(
    None, ComposedLayout(None, 32, _BACK_EXTENT_ONE), _RUN_OF_32, (B(), S(0))
)


_BLOCKS = DimVar("blocks", 1, 64)
_DYNAMIC_CTA = Topology("cta", _BLOCKS)


@module(entry="host", target=_CUDA, topologies=(_DYNAMIC_CTA, Topology("thread", 1)))
class SymbolicCtas:
    blocks = Mesh((_DYNAMIC_CTA,), layout=(_BLOCKS,))

    @prim_func(target=_CUDA, output_count=0)
    def device(x: Tensor[(_BLOCKS,), "f32"]):
        with blocks:
            pass

    @prim_func(target=cpu.Target(), output_count=0)
    def host(x: Tensor[(_BLOCKS,), "f32"]):
        launch(device, x, grid=(1, 1, 1), block=(1, 1, 1))


_GAPPED_LANES = ComposedLayout(None, 1, Layout((4, 31), (32, 1)))
_MULTI_CTA_HOLES = ComposedLayout(None, 32, Layout(((2,), (2, 32)), ((128,), (32, 1))))

GappedThreads = fill(None, _GAPPED_LANES, _RUN_OF_32, (B(), B()))
GappedThreadsValue = alloc(None, _GAPPED_LANES, _RUN_OF_32, (B(), B()))
MultiCtaHoles = fill(2, _MULTI_CTA_HOLES, _RUN_OF_32, (B(), B(), B()))
MultiCtaHolesValue = alloc(2, _MULTI_CTA_HOLES, _RUN_OF_32, (B(), B(), B()))

BackwardValue = alloc(None, ComposedLayout(None, 63, Layout((32,), (-1,))), _RUN_OF_32, (S(0),))
BackwardInCta1Value = alloc(
    2, ComposedLayout(None, 191, Layout(((1,), (32,)), ((128,), (-1,)))), _RUN_OF_32, (B(), S(0))
)
AcrossCtasValue = alloc(
    2, ComposedLayout(None, 96, Layout(((1,), (64,)), ((128,), (1,)))), _RUN_OF_64, (B(), S(0))
)
BelowCta0Value = alloc(
    2, ComposedLayout(None, -32, Layout(((1,), (32,)), ((128,), (1,)))), _RUN_OF_32, (B(), S(0))
)
BackwardFullValue = alloc(None, Layout((32,), (-1,)), _RUN_OF_32, (S(0),))
BackwardCtasValue = alloc(2, Layout(((2,), (128,)), ((128,), (-1,))), _RUN_OF_32, (B(), B()))
Thread128Value = alloc(2, Layout(((1,), (2,)), ((128,), (128,))), _RUN_OF_32, (B(), B()))
NegativeThreadValue = alloc(None, ComposedLayout(None, -32, _RUN_OF_32), _RUN_OF_32, (S(0),))
ReorderedValue = alloc(
    None, ComposedLayout(Layout((2, 2), (1, 2)), 0, Layout((4,), (1,))), _RUN_OF_32, (S(0),)
)
