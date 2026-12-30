# RUN: roundtrip %s:InstanceCalls
# RUN: dot %s:InstanceCalls --viewer | filecheck %s --check-prefix=CALLS
# RUN: dot %s:InstanceCalls | filecheck %s --check-prefix=SIMPLE
# RUN: dot %s:DimensionNames --viewer | filecheck %s --check-prefix=DIMS
# RUN: dot %s:RegionOutput --viewer | filecheck %s --check-prefix=REGION

# CALLS: [[ROOT:run__fn[0-9]+]] [label=
# CALLS: [[DYNAMIC:run__c[0-9]+]] [label={{.*}}<B>layers.*</B>
# CALLS-SAME: PORT="in0"{{[^>]*}}>{{.*}}<B>index</B>
# CALLS-SAME: PORT="in1"{{[^>]*}}>{{.*}}<B>x</B>
# CALLS-NOT: PORT="in2"
# CALLS: [[ROOT]]:pout1 -> [[DYNAMIC]]:in0
# CALLS: [[CHILD:run__c[0-9]+]] [label={{.*}}<B>child</B>
# CALLS-SAME: PORT="in0"{{[^>]*}}>{{.*}}<B>x</B>
# CALLS-NOT: PORT="in1"
# CALLS: [[ROOT]]:pout0 -> [[CHILD]]:in0
# CALLS: [[CHILD]] -> [[DYNAMIC]]:in1
# SIMPLE: label="layers.*
# SIMPLE: label="{{.*}}child
# DIMS: <B>fn first</B>
# DIMS-SAME: Tensor[(N,), &quot;f32&quot;]
# DIMS: <B>fn second</B>
# DIMS-SAME: Tuple[Tensor[(N,), &quot;f32&quot;], Tensor[(N_2,), &quot;f32&quot;]]
# REGION: <B>MeshRegion</B>
# REGION-SAME: out0

"""Viewer graphs preserve authored dimension names and route instance-call ports."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N_SHORT = DimVar("N", 1, 8)
N_WIDE = DimVar("N", 1, 16)
N_2 = DimVar("N_2", 1, 4)


@module(entry="first", target=cpu.Target())
class DimensionNames:
    @func
    def first(x: Tensor[(N_SHORT,), "f32"]):
        return x

    @func
    def second(x: Tensor[(N_WIDE,), "f32"], y: Tensor[(N_2,), "f32"]):
        return x, y


@module(entry="run")
class Leaf:
    @func
    def run(x: Tensor[(4,), "f32"], w: ConstTensor[(4,), "f32"]):
        return x * w


@module(entry="run", target=cpu.Target())
class InstanceCalls:
    child = Leaf
    layers = ModuleList(Leaf, 3)

    @func
    def run(a: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        x = child(a)
        return layers[i](x)


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 1),))
class RegionOutput:
    @func
    def run(x: Tensor[(4,), "f32"]):
        with Mesh(("thread",), (1,), names=("t",)):
            return x
