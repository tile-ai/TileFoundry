# RUN: roundtrip %s:SharedMesh | filecheck %s --check-prefix=SHARED
# RUN: roundtrip %s:SymbolicMesh | filecheck %s --check-prefix=SYMBOLIC
# RUN: roundtrip %s:LayoutName | filecheck %s --check-prefix=LAYOUT
# RUN: roundtrip %s:InLoop | filecheck %s --check-prefix=LOOP
# RUN: roundtrip %s:OnParameter | filecheck %s --check-prefix=PARAMETER
# RUN: roundtrip %s:DimNamedLikeValue | filecheck %s --check-prefix=VALUE_DIM
# RUN: roundtrip %s:DimNamedLikeMesh | filecheck %s --check-prefix=MESH_DIM
# RUN: roundtrip %s:DimNamedLikeMember | filecheck %s --check-prefix=MEMBER_DIM
# RUN: roundtrip %s:DimNamedLikeLayoutWord | filecheck %s --check-prefix=WORD_DIM
# RUN: roundtrip %s:DimNamedLikeClassWord | filecheck %s --check-prefix=CLASS_DIM
# RUN: roundtrip %s:DimNamedLikeClassCell | filecheck %s --check-prefix=CELL_DIM
# RUN: roundtrip %s:DimNamedLikeImport | filecheck %s --check-prefix=IMPORT_DIM
# RUN: roundtrip %s:ClassMeshHidden | filecheck %s --check-prefix=HIDDEN
# RUN: roundtrip %s:LocalMeshNames | filecheck %s --check-prefix=LOCAL
# RUN: roundtrip %s:ClassMeshLikeMembers | filecheck %s --check-prefix=CLASS_MESH
# RUN: roundtrip %s:WithMeshLikeLocal | filecheck %s --check-prefix=WITH_MESH
# RUN: roundtrip %s:MeshesReadAlike | filecheck %s --check-prefix=READ_ALIKE
# RUN: roundtrip %s:ClassMeshReadLikeMember | filecheck %s --check-prefix=READ_MEMBER
# RUN: roundtrip %s:WhereOnSlice | filecheck %s --check-prefix=SLICE
# RUN: roundtrip %s:WhereOnClassSlice | filecheck %s --check-prefix=CLASS_SLICE
# RUN: roundtrip %s:TopologyNamesQuoted | filecheck %s --check-prefix=QUOTED

# SHARED: cta = Mesh(("cta",), layout=(8,))
# SHARED-NEXT: y: where(storage="gmem", mesh=cta, layout=(8 @ cta, 16)) = tf.add(x, x)
# SHARED-NEXT: z: where(mesh=cta) = tf.add(y, x)

# SYMBOLIC: N = DimVar("N", 1, 32)
# SYMBOLIC: cta = Mesh((Topology("cta", N),), layout=(N,))
# SYMBOLIC-NEXT: y: where(mesh=cta) = tf.add(x, x)

# LAYOUT: N_3 = DimVar("N", 1, 16)
# LAYOUT: y: where(layout=(N_3 @ cta, 16)) = tf.add(N_2, N_2)

# LOOP: row: where(storage="gmem") = tf.index_select(x, v0)

# PARAMETER: cta = Mesh(("cta",), layout=(8,))
# PARAMETER-NEXT: x: where(mesh=cta, storage="gmem") = x

# VALUE_DIM: x_2 = DimVar("x", 1, 32)
# VALUE_DIM: cta = Mesh((Topology("cta", x_2),), layout=(x_2,))
# VALUE_DIM-NEXT: y: where(layout=(x_2 @ cta, 16), mesh=cta) = tf.add(x, x)

# MESH_DIM: cta_2 = DimVar("cta", 1, 32)
# MESH_DIM: cta = Mesh(("cta",), layout=(8,))
# MESH_DIM-NEXT: y: where(layout=(cta_2 @ cta, 16), mesh=cta) = tf.add(x, x)

# MEMBER_DIM: leaf_2 = DimVar("leaf", 1, 32)
# MEMBER_DIM-NEXT: f_2 = DimVar("f", 1, 32)
# MEMBER_DIM-NEXT: Leaf_2 = DimVar("Leaf", 1, 32)
# MEMBER_DIM: cta = Mesh((Topology("cta", f_2),), layout=(f_2,))
# MEMBER_DIM-NEXT: cta_2 = Mesh((Topology("cta", Leaf_2),), layout=(Leaf_2,))
# MEMBER_DIM-NEXT: y: where(layout=(leaf_2 @ cta, 16), mesh=cta) = tf.add(x, x)
# MEMBER_DIM-NEXT: z: where(mesh=cta_2) = tf.add(y, x)

# WORD_DIM: _2 = DimVar("_", 1, 32)
# WORD_DIM-NEXT: D_2 = DimVar("D", 1, 32)
# WORD_DIM: y: where(layout=(_2, _)) = tf.add(x, x)
# WORD_DIM-NEXT: z: where(layout=(_, D_2)) = tf.add(y, x)

# CLASS_DIM: _2 = DimVar("_", 1, 32)
# CLASS_DIM-NEXT: _class_2 = DimVar("__class__", 1, 32)
# CLASS_DIM: gpu = Mesh(("gpu",), layout=(_2,), names=("shard",))
# CLASS_DIM: gpu_2 = Mesh((Topology("gpu", _class_2),), layout=(_class_2,))
# CLASS_DIM-NEXT: y: where(mesh=gpu_2) = tf.exp(x)

# CELL_DIM: _class_2 = DimVar("__class__", 1, 32)
# CELL_DIM: class DimNamedLikeClassCell:
# CELL_DIM-NEXT: gpu = Mesh(("gpu",), layout=(_class_2,), names=("shard",))
# CELL_DIM: y: where(mesh=gpu) = tf.exp(x)
# CELL_DIM-NEXT: {{v[0-9]+}} = tf.exp(y)

# IMPORT_DIM: tf_2 = DimVar("tf", 1, 32)
# IMPORT_DIM: cta = Mesh((Topology("cta", tf_2),), layout=(tf_2,))
# IMPORT_DIM-NEXT: y: where(mesh=cta) = tf.add(x, x)

# HIDDEN: gpu_2 = Mesh(("gpu",), layout=(2,), names=("shard",))
# HIDDEN: with gpu_2:
# HIDDEN-NEXT: gpu = tf.exp(x)
# HIDDEN-NEXT: y: where(mesh=gpu_2) = tf.exp(x)

# LOCAL: cta_2 = Mesh(("cta",), layout=(8,))
# LOCAL-NEXT: tf_2 = Mesh((Topology("tf", 8),), layout=(8,))
# LOCAL-NEXT: for_2 = Mesh((Topology("for", 8),), layout=(8,))
# LOCAL-NEXT: y: where(mesh=cta_2) = cta(x)
# LOCAL-NEXT: z: where(mesh=tf_2) = tf.add(y, x)
# LOCAL-NEXT: w: where(mesh=for_2) = tf.add(z, x)

# CLASS_MESH: B_5_2 = DimVar("B_5", 1, 32)
# CLASS_MESH: class ClassMeshLikeMembers:
# CLASS_MESH-NEXT: B_5 = Mesh(("B",), layout=(2,), names=("shard",))
# CLASS_MESH: B_2: Tensor[(8, B_5_2), "f32", ((2 @ B_5.shard, 4, B_5_2), (4 * B_5_2, B_5_2, 1))]
# CLASS_MESH: with B_5:
# CLASS_MESH-NEXT: B_4 = tf.exp(B_2)
# CLASS_MESH-NEXT: with B_5:
# CLASS_MESH-NEXT: y = tf.exp(B_4)

# WITH_MESH: with Mesh(("B",), layout=(2,), names=("shard",)) as B_3:
# WITH_MESH-NEXT: B_2 = tf.exp(x)
# WITH_MESH-NEXT: with Mesh(("B",), layout=(2,), names=("shard",)) as B_4:
# WITH_MESH-NEXT: y = tf.exp(B_2)

# READ_ALIKE: class MeshesReadAlike:
# READ_ALIKE-NEXT: ℬ_2 = Mesh(("\u212c_2",), layout=(2,), names=("shard",))
# READ_ALIKE-NEXT: B_3 = Mesh(("B",), layout=(2,), names=("shard",))
# READ_ALIKE: with ℬ_2:
# READ_ALIKE: with B_3:

# READ_MEMBER: class ClassMeshReadLikeMember:
# READ_MEMBER-NEXT: ℬ_2_2 = Mesh(("\u212c_2",), layout=(2,), names=("shard",))
# READ_MEMBER: def B_2(
# READ_MEMBER: with ℬ_2_2:

# SLICE: def g(
# SLICE: with Mesh(thread[16:], layout=(16,), names=("group",)) as thread_2:
# SLICE-NEXT: out: where(mesh=thread_2) = tf.reshard(
# SLICE: def f(
# SLICE: with thread[16:] as thread_3:
# SLICE-NEXT: out: where(mesh=thread_3) = tf.reshard(

# CLASS_SLICE: def run(
# CLASS_SLICE: thread = Mesh((Topology("thread", 32),), layout=ComposedLayout(
# CLASS_SLICE-NEXT: inner=None,
# CLASS_SLICE-NEXT: offset=16,
# CLASS_SLICE-NEXT: outer=Layout((16,), (1,)),
# CLASS_SLICE-NEXT: ), names=("t",))
# CLASS_SLICE-NEXT: out: where(mesh=thread) = tf.add(x, x)

# QUOTED: with Mesh(("A\u212a",), layout=(2,), names=("t",)) as
# QUOTED-NEXT: y: where(layout=(16 @ 'AK',)) = tf.add(x, x)
# QUOTED-NEXT: z: where(layout=(16 @ 'a-b',) @ {'for' @ B()}) = tf.add(y, x)
# QUOTED-NEXT: w: where(layout=(16 @ cta,)) = tf.add(z, x)

"""A where(...) annotation prints on the line that defines its value, naming what the file binds.

The topology `\u212c_2` begins with U+212C, script capital B, which Python reads as `B`; the
READ_ALIKE and READ_MEMBER checks write it as the character itself. The topology `A\u212a`
(U+212A, the Kelvin sign) would read as `AK` written bare, `for` would not parse, and `a-b`
would read as a subtraction, so a where layout quotes all three; the QUOTED check writes the
Kelvin sign as itself.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 32)
NARROW_N = DimVar("N", 1, 16)
X = DimVar("x", 1, 32)
CTA = DimVar("cta", 1, 32)
F = DimVar("f", 1, 32)
LEAF = DimVar("leaf", 1, 32)
LEAF_CLASS = DimVar("Leaf", 1, 32)
WILDCARD = DimVar("_", 1, 32)
BROADCAST = DimVar("D", 1, 32)
CLASS_CELL = DimVar("__class__", 1, 32)
TF = DimVar("tf", 1, 32)
MESH_SUFFIX = DimVar("B_5", 1, 32)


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


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class LayoutName:
    @func
    def f(N_2: Tensor[(N, 16), "bf16"]) -> Tensor[(N, 16), "bf16"]:
        y: where(layout=(NARROW_N @ cta, 16)) = tf.add(N_2, N_2)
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


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeValue:
    @func
    def f(x: Tensor[(X, 16), "bf16"]) -> Tensor[(X, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", X),), Layout((X,), (1,)))
        y: where(layout=(X @ cta, 16), mesh=cta_mesh) = tf.add(x, x)
        return y


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeMesh:
    @func
    def f(x: Tensor[(CTA, 16), "bf16"]) -> Tensor[(CTA, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", 8),), Layout((8,), (1,)))
        y: where(layout=(CTA @ cta, 16), mesh=cta_mesh) = tf.add(x, x)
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


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeLayoutWord:
    @func
    def f(x: Tensor[(WILDCARD, BROADCAST), "bf16"]) -> Tensor[(WILDCARD, BROADCAST), "bf16"]:
        y: where(layout=(WILDCARD, _)) = tf.add(x, x)
        z: where(layout=(_, BROADCAST)) = tf.add(y, x)
        return z


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", WILDCARD),))
class DimNamedLikeClassWord:
    mesh = Mesh((Topology("gpu", WILDCARD),), Layout((WILDCARD,), (1,)), names=("shard",))

    @func
    def f(x: Tensor[(8, 4), "f32", ShardLayout(Layout((8, 4), (4, 1)), (S(0),), mesh), "gmem"]):
        cell_mesh = Mesh((Topology("gpu", CLASS_CELL),), Layout((CLASS_CELL,), (1,)))
        y: where(mesh=cell_mesh) = tf.exp(x)
        return y


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", CLASS_CELL),))
class DimNamedLikeClassCell:
    mesh = Mesh((Topology("gpu", CLASS_CELL),), Layout((CLASS_CELL,), (1,)), names=("shard",))

    @func
    def f(x: Tensor[(8, 4), "f32", ShardLayout(Layout((8, 4), (4, 1)), (S(0),), mesh), "gmem"]):
        with mesh:
            y: where(mesh=mesh) = tf.exp(x)
            return tf.exp(y)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class DimNamedLikeImport:
    @func
    def f(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", TF),), Layout((TF,), (1,)))
        y: where(mesh=cta_mesh) = tf.add(x, x)
        return y


@module(entry="f", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class ClassMeshHidden:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        with mesh:
            gpu = tf.exp(x)
            y: where(mesh=mesh) = tf.exp(x)
            return tf.add(gpu, y)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 8),))
class LocalMeshNames:
    @func
    def cta(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        return tf.add(x, x)

    @func
    def f(x: Tensor[(8, 16), "bf16"]) -> Tensor[(8, 16), "bf16"]:
        cta_mesh = Mesh((Topology("cta", 8),), Layout((8,), (1,)))
        tf_mesh = Mesh((Topology("tf", 8),), Layout((8,), (1,)))
        for_mesh = Mesh((Topology("for", 8),), Layout((8,), (1,)))
        y: where(mesh=cta_mesh) = cta(x)
        z: where(mesh=tf_mesh) = tf.add(y, x)
        w: where(mesh=for_mesh) = tf.add(z, x)
        return w


@module(entry="f", target=cpu.Target(), topologies=(Topology("B", 2),))
class ClassMeshLikeMembers:
    mesh = Mesh(("B",), (2,), names=("shard",))

    @func
    def B_3(x: Tensor[(8, 4), "f32", "gmem"]):
        return tf.exp(x)

    @func
    def f(B_2: Tensor[(8 @ mesh.shard, MESH_SUFFIX), "f32", "gmem"]):
        with mesh:
            B_4 = tf.exp(B_2)
        with mesh:
            y = tf.exp(B_4)
            return tf.exp(y)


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


@module(entry="f", target=cpu.Target(), topologies=(Topology("B", 2), Topology("\u212c_2", 2)))
class MeshesReadAlike:
    mesh = Mesh(("B",), (2,), names=("shard",))
    right = Mesh(("\u212c_2",), (2,), names=("shard",))

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        with mesh:
            y = tf.exp(x)
            return tf.exp(y)

    @func
    def g(x: Tensor[(8 @ right.shard, 4), "f32", "gmem"]):
        with right:
            y = tf.exp(x)
            return tf.exp(y)


@module(entry="f", target=cpu.Target(), topologies=(Topology("\u212c_2", 2),))
class ClassMeshReadLikeMember:
    mesh = Mesh(("\u212c_2",), (2,), names=("shard",))

    @func
    def B_2(x: Tensor[(8, 4), "f32", "gmem"]):
        return tf.exp(x)

    @func
    def f(x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"]):
        with mesh:
            y = tf.exp(x)
            return tf.exp(y)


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


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class WhereOnClassSlice:
    t = Mesh(("thread",), (32,), names=("t",))
    s = t[16:32]

    @func
    def run(x: Tensor[(16,), "f32"]):
        out: where(mesh=s) = tf.add(x, x)
        return out


@module(
    entry="f",
    target=cpu.Target(),
    topologies=(
        Topology("A\u212a", 2),
        Topology("AK", 4),
        Topology("for", 2),
        Topology("a-b", 2),
        Topology("cta", 2),
    ),
)
class TopologyNamesQuoted:
    @func
    def f(x: Tensor[(16,), "f32"]):
        with Mesh(("A\u212a",), layout=(2,), names=("t",)):
            y: where(layout=(16 @ "A\u212a",)) = tf.add(x, x)
            z: where(layout=(16 @ "a-b",) @ {"for" @ B()}) = tf.add(y, x)
            w: where(layout=(16 @ cta,)) = tf.add(z, x)
            return w
