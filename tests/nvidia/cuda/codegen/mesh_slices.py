# RUN: not emit %s:Backward 2>&1 | filecheck %s --check-prefix=REFUSE0
# RUN: not emit %s:BackwardInCta1 2>&1 | filecheck %s --check-prefix=REFUSE1
# RUN: not emit %s:AcrossCtas 2>&1 | filecheck %s --check-prefix=REFUSE2
# RUN: not emit %s:BelowCta0 2>&1 | filecheck %s --check-prefix=REFUSE3
# RUN: emit %s:StridedInner | filecheck %s --check-prefix=OFFSET0
# RUN: emit %s:OneCtaThreads | filecheck %s --check-prefix=OFFSET1
# RUN: emit %s:WholeCtas | filecheck %s --check-prefix=OFFSET2
# RUN: emit %s:OneUnitAxisBack | filecheck %s --check-prefix=OFFSET3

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
