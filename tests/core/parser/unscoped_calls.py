"""A logical HIR function and a TIR function: neither needs a mesh scope around its calls."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="logical", target=cpu.Target())
class Logical:
    @func
    def logical(x: Tensor[(4,), "f32"]):
        return tf.add(x, x)


@module(entry="tir", target=cpu.Target())
class Tir:
    @prim_func
    def tir(x: Tensor[(4,), "f32"]):
        _ptr = T.ptr_of(x)
        with Mesh((Topology("thread", 1),), (1,), names=("unit",)) as _mesh:
            _value = T.ptr_of(x)
        _ptr2 = T.ptr_of(x)

# RUN: roundtrip %s:Logical | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="logical", target=cpu.Target())
# CHECK0: class Logical:
# CHECK0: @func
# CHECK0: def logical(
# CHECK0: x: Tensor[(4,), "f32"]
# CHECK0: ) -> Tensor[(4,), "f32"]:
# CHECK0: v0 = tf.add(x, x)
# CHECK0: return v0
# RUN: roundtrip %s:Tir | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="tir", target=cpu.Target())
# CHECK1: class Tir:
# CHECK1: @prim_func(target=cpu.Target())
# CHECK1: def tir(x: Tensor[(4,), "f32"]):
# CHECK1: _ptr = T.ptr_of(x)
# CHECK1: with Mesh((Topology("thread", 1),), layout=(1,), names=("unit",)) as _mesh:
# CHECK1: _value = T.ptr_of(x)
# CHECK1: _ptr2 = T.ptr_of(x)
