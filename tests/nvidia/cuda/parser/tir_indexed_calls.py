# RUN: roundtrip %s:Root | filecheck %s --check-prefix=INDEXED
# RUN: not as_script %s:MixedDynamic 2>&1 | filecheck %s --check-prefix=MIXED_DYNAMIC
# RUN: not as_script %s:Bool 2>&1 | filecheck %s --check-prefix=BOOL
# RUN: not as_script %s:Float 2>&1 | filecheck %s --check-prefix=FLOAT
# RUN: not as_script %s:Negative 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not as_script %s:PastEnd 2>&1 | filecheck %s --check-prefix=PAST_END
# RUN: not as_script %s:LaterDeclaration 2>&1 | filecheck %s --check-prefix=LATER_DECLARATION

# INDEXED: a.layers[2].run(x)
# INDEXED: a.layers[i].run(x)
# INDEXED: a.mixed[1].run(x)
# MIXED_DYNAMIC: ParseError: {{.*}}variable index requires the same definition
# BOOL: ParseError: {{.*}}index must be an integer scalar
# FLOAT: ParseError: {{.*}}index must be an integer scalar
# NEGATIVE: ParseError: {{.*}}index -1 out of range for N=3
# PAST_END: ParseError: {{.*}}{{'a\.layers\.3\.run'.*index 3 out of range for N=3}}
# LATER_DECLARATION: DeclarationOrderError: 'later' is declared later in @module 'LaterDeclaration'; declare it before use

"""Named TIR calls through indexed child slots, by constant and run-time index."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="run", topologies=(Topology("thread", 32),))
class Leaf:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="run", topologies=(Topology("thread", 32),))
class Other:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="run", topologies=(Topology("thread", 32),))
class Stack:
    layers = ModuleList(Leaf, 3)
    mixed = ModuleList((Leaf, Other))

    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class Root:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[2].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)


@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class MixedDynamic:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[2].run(x)
        a.layers[i].run(x)
        a.mixed[i].run(x)



@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class Bool:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[True].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)



@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class Float:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[0.5].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)



@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class Negative:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[-1].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)



@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class PastEnd:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[3].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)



later = T.copy


@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class LaterDeclaration:
    a = Stack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[2].run(x)
        a.layers[i].run(x)
        later(x)

    @prim_func(target=CUDA)
    def later(x: Tensor[(8,), "f32"]):
        pass
