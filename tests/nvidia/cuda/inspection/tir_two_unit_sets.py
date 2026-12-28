# RUN: as_script %s:TirTwoUnitSets | filecheck %s
# RUN: roundtrip %s:TirTwoUnitSets | filecheck %s
# CHECK: layout=ShardLayout(

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="run", target=CUDA, topologies=(Topology("cta", 1), Topology("thread", 32)))
class TirTwoUnitSets:
    both = Mesh((Topology("cta", 1), Topology("thread", 32)), layout=(1, 32), names=("block", "thread"))

    @prim_func(target=CUDA)
    def run(x: Tensor[(1, 16), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as c:
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with t[16:32] as s:
                    view = T.tensor_view(T.ptr_of(x), layout=ShardLayout(layout=Layout((1, 16), (16, 1)), attrs=(S(0), S(1)), mesh=both[0, 16:32]), shape=(1, 16))
