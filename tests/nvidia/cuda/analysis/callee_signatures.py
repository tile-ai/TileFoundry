# RUN: roundtrip %s:Storage
# RUN: not tilefoundry analyze %s:Storage --compute-cost 2>&1 | filecheck %s --check-prefix=STORAGE
# RUN: not tilefoundry analyze %s:Layout --compute-cost 2>&1 | filecheck %s --check-prefix=LAYOUT
# RUN: not tilefoundry analyze %s:Meshes --compute-cost 2>&1 | filecheck %s --check-prefix=MESH
# RUN: not tilefoundry analyze %s:Bodiless --compute-cost 2>&1 | filecheck %s --check-prefix=BODILESS
# RUN: not tilefoundry analyze %s:Recursive --compute-cost 2>&1 | filecheck %s --check-prefix=RECURSIVE
# STORAGE: callee 'helper' has incompatible signatures at 'root/{{.*}}' and 'root/{{.*}}': {{.*}}GMEM{{.*}} versus {{.*}}SMEM
# LAYOUT: callee 'helper' has incompatible signatures at {{.*}}strides=(8, 1){{.*}} versus {{.*}}strides=(1, 4)
# MESH: callee 'helper' has incompatible signatures at 'root/first{{.*}}' and 'root/second{{.*}}': {{.*}}offset=2
# BODILESS: cannot analyze Function 'helper' without a body at 'root/helper'
# RECURSIVE: 'helper' is declared later in @module 'Recursive'; declare it before use

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_CTA = (Topology("cta", 4),)


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Storage:
    @func
    def helper(x: Tensor[(4, 8), "f32", "umat"]):
        return x + x

    @func
    def root(left: Tensor[(4, 8), "f32"]):
        right = tf.reshard(left, (4, 8), "smem")
        return helper(left), helper(right)


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Layout:
    @func
    def helper(x: Tensor[(4, 8), "f32"]):
        return x + x

    @func
    def root(left: Tensor[(4, 8), "f32"], right: Tensor[(4, 8), "f32", ((4, 8), (1, 4))]):
        return helper(left), helper(right)


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Meshes:
    @func
    def helper(x: Tensor[(4, 8), "f32"]):
        return x + x

    @func
    def root(left: Tensor[(4, 8), "f32"]):
        with Mesh(("cta",), layout=(4,), names=("a",)) as cta:
            with cta[:2]:
                first = helper(left)
            with cta[2:]:
                second = helper(left)
        return first, second



@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Bodiless:
    @func
    def helper(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        pass

    @func
    def root(x: Tensor[(4,), "f32"]):
        return helper(x)



@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Recursive:
    @func
    def helper(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return helper(x)

    @func
    def root(x: Tensor[(4,), "f32"]):
        return helper(x)
