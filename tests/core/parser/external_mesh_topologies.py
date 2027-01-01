"""A Mesh written outside the module names its topology by string until the module says which.

Each place a Mesh or a type reaches the function resolves it, with the parent of a slice, nested
layouts and tuple fields: a where mesh, a with header, a type, an op attribute, an allocation and
a class or body binding, which resolves its parent before a static call can read it. A Mesh with
nothing to resolve keeps its identity, yet two class body names of one Mesh stay two bindings.
Reading only a shape takes no Mesh in, so an undeclared topology is refused only where it is used.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from tilefoundry.dsl import *
from tilefoundry.ir import types
from tilefoundry.target import cpu

THREADS = Mesh(("thread",), (32,), names=("t",))
BLOCK = Mesh(("cta",), (1,), names=("b",))
GPUS = Mesh(("gpu",), (2,), names=("shard",))
QUAD = Mesh(("gpu",), (4,), names=("shard",))
BOX = Mesh((Topology("gpu", 4),), (2, 2), names=("p", "q"))
WARPS = Mesh(("warp",), (2,), names=("w",))
HALF = QUAD[0:2]
CUT = dataclasses.replace(HALF, topologies=(Topology("gpu", 4),))
ROWS = Layout((8, 4), (4, 1))
SPLIT = ShardLayout(ROWS, (S(0),), GPUS)
NESTED = ShardLayout(ShardLayout(ROWS, (S(1),), THREADS), (S(0),), GPUS)
COMPOSED = ComposedLayout(None, 0, SPLIT)
Surface = Tensor[(8, 4), "f32", SPLIT, "gmem"]
Pair = types.TupleType((Surface, Surface))
CutPair = types.TupleType((Tensor[(8, 4), "f32", ShardLayout(ROWS, (S(0),), CUT), "gmem"],) * 2)
MESHES = (THREADS,)
parts = SimpleNamespace(THREADS=THREADS, WARPS=WARPS)


def pick():
    return QUAD[0:2]


def tensor(mesh):
    return Tensor[(mesh.parent.topologies[0].size,), "f32", "rmem"]


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class WhereAttribute:
    @func
    def run(x: Tensor[(16,), "f32"]):
        out: where(mesh=parts.THREADS) = tf.add(x, x)
        return out

# RUN: roundtrip %s:WhereAttribute | filecheck %s --check-prefix=WHERE
# WHERE: thread = Mesh((Topology("thread", 32),), layout=(32,), names=("t",))
# WHERE-NEXT: out: where(mesh=thread) = tf.add(x, x)


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class WithAttribute:
    @func
    def run(x: Tensor[(16,), "f32"]):
        with parts.THREADS:
            return tf.add(x, x)


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class WithItem:
    @func
    def run(x: Tensor[(16,), "f32"]):
        with MESHES[0]:
            return tf.add(x, x)

# RUN: roundtrip %s:WithAttribute | filecheck %s --check-prefix=WITH
# RUN: roundtrip %s:WithItem | filecheck %s --check-prefix=WITH
# WITH: with Mesh(("thread",), layout=(32,), names=("t",)) as thread:
# WITH-NEXT: v0 = tf.add(x, x)


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class WithBinding:
    m = BOX

    @func
    def f(x: Tensor[(8, 4), "f32"]):
        with m as w:
            return tf.reshard(x, (2 @ m.p, 4, 2 @ w.q, 2), "gmem")

@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class TwoBindings:
    m = BOX
    w = BOX

    @func
    def f(x: Tensor[(8, 4), "f32", (2 @ m.p, 4, 2 @ w.q, 2), "gmem"]):
        return x

# RUN: roundtrip %s:WithBinding | filecheck %s --check-prefix=WITH-BINDING
# WITH-BINDING: gpu = Mesh((Topology("gpu", 4),), layout=(2, 2), names=("p", "q"))
# WITH-BINDING: with gpu:
# WITH-BINDING-NEXT: v0 = tf.reshard(x, layout=(2 @ gpu.p, 4, 2 @ gpu.q, 2), storage="gmem")
# RUN: not as_script %s:TwoBindings 2>&1 | filecheck %s --check-prefix=TWO-BINDINGS
# TWO-BINDINGS: ParseError: shard layout references a non-lexical Mesh binding


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class NestedWith:
    @func
    def run(x: Tensor[(16,), "f32"]):
        with BLOCK:
            with Mesh(("thread",), (32,), names=("t",)):
                return tf.add(x, x)


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 16)))
class NestedWithTooWide:
    @func
    def run(x: Tensor[(16,), "f32"]):
        with BLOCK:
            with Mesh(("thread",), (32,), names=("t",)):
                return tf.add(x, x)

# RUN: roundtrip %s:NestedWith | filecheck %s --check-prefix=NESTING
# NESTING: with Mesh(("cta",), layout=(1,), names=("b",)) as cta:
# NESTING-NEXT: with Mesh(("thread",), layout=(32,), names=("t",)) as thread:
# RUN: not as_script %s:NestedWithTooWide 2>&1 | filecheck %s --check-prefix=TOO-WIDE
# TOO-WIDE: ParseError: mesh topology 'thread' has 32 units, exceeding declared extent 16


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2), Topology("thread", 32)))
class Layouts:
    @func
    def f(
        nested: Tensor[(8, 4), "f32", NESTED, "gmem"],
        outer: Tensor[(8, 4), "f32", COMPOSED, "gmem"],
        inner: Tensor[(8, 4), "f32", (8, 4) | SPLIT, "gmem"],
        pair: Pair,
    ):
        return nested

# RUN: roundtrip %s:Layouts | filecheck %s --check-prefix=LAYOUTS
# LAYOUTS: gpu = Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",))
# LAYOUTS: mesh=Mesh((Topology("thread", 32),), layout=(32,), names=("t",)),
# LAYOUTS: outer=ShardLayout(
# LAYOUTS: (8, 4) | ShardLayout(
# LAYOUTS: pair: Tuple[Tensor[(8, 4), "f32",


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class Slices:
    half = HALF

    @func
    def f(
        a: Tensor[(8, 4), "f32", ShardLayout(ROWS, (S(0),), HALF), "gmem"],
        b: Tensor[(8, 4), "f32", ShardLayout(ROWS, (S(0),), half), "gmem"],
    ):
        return a

# RUN: roundtrip %s:Slices | filecheck %s --check-prefix=SLICES
# SLICES: gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("shard",))
# SLICES: mesh=gpu[:2],
# SLICES: mesh=gpu[:2],


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class ParentOnly:
    @func
    def f(pair: CutPair):
        return pair

# RUN: roundtrip %s:ParentOnly | filecheck %s --check-prefix=PARENT-ONLY
# PARENT-ONLY: gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("shard",))
# PARENT-ONLY: pair: Tuple[Tensor[(8, 4), "f32",


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class SliceScope:
    half = HALF

    @func
    def f(x: Tensor[(8, 4), "f32"]):
        with half:
            return tf.reshard(x, (8 @ half.shard, 4), "gmem")

# RUN: roundtrip %s:SliceScope | filecheck %s --check-prefix=SLICE-SCOPE
# SLICE-SCOPE: gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("shard",))
# SLICE-SCOPE: with gpu[:2] as gpu_2:
# SLICE-SCOPE-NEXT: v0 = tf.reshard(x, layout=(2 @ gpu_2.shard, 4, 4), storage="gmem")


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class ClassSlice:
    m = HALF

    @prim_func
    def run(x: Tensor[(8, 4), "f32"]):
        y = T.alloc_tensor(tensor(m))


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class NotATopology:
    m = Mesh((0,), (4,), names=("p",))

    @prim_func
    def run(x: Tensor[(8, 4), "f32"]):
        pass


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 4),))
class BodySlice:
    @prim_func
    def run(x: Tensor[(8, 4), "f32"]):
        h = pick()
        y = T.alloc_tensor(tensor(h))

# RUN: roundtrip %s:ClassSlice | filecheck %s --check-prefix=PARENT-SIZE
# RUN: roundtrip %s:BodySlice | filecheck %s --check-prefix=PARENT-SIZE
# PARENT-SIZE: y = T.alloc_tensor(tensor_type=Tensor[(4,), "f32", "rmem"])
# RUN: not as_script %s:NotATopology 2>&1 | filecheck %s --check-prefix=NOT-A-TOPOLOGY
# NOT-A-TOPOLOGY: ParseError: Mesh topologies must be names or Topology objects


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class Reshard:
    @func
    def f(x: Tensor[(8, 4), "f32"]):
        return tf.reshard(x, SPLIT, "gmem")

# RUN: roundtrip %s:Reshard | filecheck %s --check-prefix=RESHARD
# RESHARD: gpu = Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",))
# RESHARD: v0 = tf.reshard(x, layout=ShardLayout(


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class TypeArgument:
    @func
    def f(x: Tensor[(8, 4), "f32"]):
        return tf.zeros(type=Surface)

# RUN: roundtrip %s:TypeArgument | filecheck %s --check-prefix=TYPE-ARGUMENT
# TYPE-ARGUMENT: gpu = Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",))
# TYPE-ARGUMENT: v0 = tf.zeros(


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class Allocation:
    @prim_func
    def run(x: Surface):
        y: Surface = T.alloc_tensor(tensor_type=Surface)

# RUN: roundtrip %s:Allocation | filecheck %s --check-prefix=ALLOCATION
# ALLOCATION: mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",)),
# ALLOCATION: y = T.alloc_tensor(
# ALLOCATION: mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",)),


@module(entry="f", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ShapeOnly:
    @func
    def f(a: Tensor[WARPS.shape, "f32"], b: Tensor[parts.WARPS.shape, "f32"]):
        return a


@module(entry="run", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class LayoutShapeOnly:
    @prim_func
    def run(x: Tensor[(8, 4), "f32"]):
        q = ShardLayout(ROWS, (S(0),), WARPS)
        y = T.alloc_tensor(Tensor[q.shape, "f32", "rmem"])


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class Undeclared:
    @func
    def run(x: Tensor[(16,), "f32"]):
        out: where(mesh=WARPS) = tf.add(x, x)
        return out

# RUN: roundtrip %s:ShapeOnly
# RUN: roundtrip %s:LayoutShapeOnly
# RUN: not as_script %s:Undeclared 2>&1 | filecheck %s --check-prefix=UNDECLARED
# UNDECLARED: ParseError: topology 'warp' not declared by @module
