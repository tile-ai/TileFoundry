# RUN: roundtrip %s:SharedMesh | filecheck %s --check-prefix=SHARED
# RUN: roundtrip %s:SymbolicMesh | filecheck %s --check-prefix=SYMBOLIC
# RUN: roundtrip %s:InLoop | filecheck %s --check-prefix=LOOP
# RUN: roundtrip %s:OnParameter | filecheck %s --check-prefix=PARAMETER
# RUN: roundtrip %s:WhereOnSlice | filecheck %s --check-prefix=SLICE
# RUN: roundtrip %s:DimNamedLikeValue | filecheck %s --check-prefix=VALUE_DIM
# RUN: roundtrip %s:DimNamedLikeMember | filecheck %s --check-prefix=MEMBER_DIM
# RUN: roundtrip %s:ClassMeshHidden | filecheck %s --check-prefix=HIDDEN
# RUN: roundtrip %s:WithMeshLikeLocal | filecheck %s --check-prefix=WITH_MESH

# SHARED: cta = Mesh((Topology("cta", 8),), layout=(8,))
# SHARED-NEXT: y: where(storage="gmem", mesh=cta, layout=(8 @ cta, 16)) = tf.add(x, x)
# SHARED-NEXT: z: where(mesh=cta) = tf.add(y, x)

# SYMBOLIC: N = DimVar("N", 1, 32)
# SYMBOLIC: cta = Mesh((Topology("cta", N),), layout=(N,))
# SYMBOLIC-NEXT: y: where(mesh=cta) = tf.add(x, x)

# LOOP: row: where(storage="gmem") = tf.index_select(x, v0)

# PARAMETER: cta = Mesh((Topology("cta", 8),), layout=(8,))
# PARAMETER-NEXT: x: where(mesh=cta, storage="gmem") = x

# SLICE: def g(
# SLICE: with Mesh(thread[16:], layout=(16,), names=("group",)) as thread_2:
# SLICE-NEXT: out: where(mesh=thread_2) = tf.reshard(
# SLICE: def f(
# SLICE: with thread[16:] as thread_3:
# SLICE-NEXT: out: where(mesh=thread_3) = tf.reshard(

# VALUE_DIM: x_2 = DimVar("x", 1, 32)
# VALUE_DIM: y: where(layout=(x_2 @ cta, 16), mesh=cta) = tf.add(x, x)

# MEMBER_DIM: leaf_2 = DimVar("leaf", 1, 32)
# MEMBER_DIM: y: where(layout=(leaf_2 @ cta, 16), mesh=cta) = tf.add(x, x)

# HIDDEN: gpu_2 = Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",))
# HIDDEN: with gpu_2:
# HIDDEN-NEXT: gpu = tf.exp(x)
# HIDDEN-NEXT: y: where(mesh=gpu_2) = tf.exp(x)

# WITH_MESH: B_2 = tf.exp(x)
# WITH_MESH-NEXT: with Mesh(("B",), layout=(2,), names=("shard",)) as B_3:
# WITH_MESH-NEXT: y = tf.exp(B_2)

"""A ``where(...)`` prints on the line that defines its value and loads back.

A dimension, a class mesh and a ``with`` name stay apart from the values, functions and slots
of the file.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 32)
X = DimVar("x", 1, 32)
F = DimVar("f", 1, 32)
LEAF = DimVar("leaf", 1, 32)
LEAF_CLASS = DimVar("Leaf", 1, 32)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class SharedMesh:
    @func
    def f(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", 8),), Layout((8,), (1,)))
        y: where(storage="gmem", mesh=cta_mesh, layout=(8 @ cta, 16)) = tf.add(x, x)
        z: where(mesh=cta_mesh) = tf.add(y, x)
        return z


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class SymbolicMesh:
    @func
    def f(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", N),), Layout((N,), (1,)))
        y: where(mesh=cta_mesh) = tf.add(x, x)
        return y


@module(entry="f", target=cpu.Target())
class InLoop:
    @func
    def f(x: Tensor[(5, 3), "f32"], h0: Tensor[(1, 3), "f32"]):
        h = h0
        for t in range(5):
            row: where(storage="gmem") = tf.index_select(x, tf.reshape(t, new_shape=(1,)), dim=0)
            h = h + row
        return h


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class OnParameter:
    @func
    def f(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", 8),), Layout((8,), (1,)))
        z: where(mesh=cta_mesh, storage="gmem") = x
        return tf.add(z, z)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class WhereOnSlice:
    @func
    def f(x: Tensor[(16, 32), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with t[16:32] as s:
                    out: where(mesh=s) = tf.reshard(
                        x, ShardLayout(layout=Layout((16, 32), (32, 1)), attrs=(B(),), mesh=s), "gmem"
                    )
                    return out

    @func
    def g(x: Tensor[(16, 32), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with Mesh(t[16:32], layout=(16,), names=("group",)) as s:
                    out: where(mesh=s) = tf.reshard(
                        x, ShardLayout(layout=Layout((16, 32), (32, 1)), attrs=(B(),), mesh=s), "gmem"
                    )
                    return out


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeValue:
    @func
    def f(x: Tensor[(X, 16), "bf16"]) -> Tensor[(X, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", X),), Layout((X,), (1,)))
        y: where(layout=(X @ cta, 16), mesh=cta_mesh) = tf.add(x, x)
        return y


@module(entry="forward")
class Leaf:
    @func
    def forward(c: Tensor[(4, 3), "f32"]):
        return c + 1.0


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeMember:
    leaf = Leaf

    @func
    def f(x: Tensor[(LEAF, 16), "bf16"]) -> Tensor[(LEAF, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", F),), Layout((F,), (1,)))
        leaf_mesh = Mesh((Topology("cta", LEAF_CLASS),), Layout((LEAF_CLASS,), (1,)))
        y: where(layout=(LEAF @ cta, 16), mesh=cta_mesh) = tf.add(x, x)
        z: where(mesh=leaf_mesh) = tf.add(y, x)
        return z


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ClassMeshHidden:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        with mesh:
            gpu = tf.exp(x)
            y: where(mesh=mesh) = tf.exp(x)
            return tf.add(gpu, y)


@module(entry="f", target=cpu.Target(), topologies=(Topology("B", 2),))
class WithMeshLikeLocal:
    mesh = Mesh(("B",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8, 4), "f32", "gmem"]):
        with mesh:
            B_2 = tf.exp(x)
        with mesh:
            y = tf.exp(B_2)
            return tf.exp(y)
