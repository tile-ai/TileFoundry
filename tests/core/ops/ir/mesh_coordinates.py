# RUN: roundtrip %s:ScalarCoordinate
# RUN: tilefoundry analyze %s:ScalarCoordinate | filecheck %s --check-prefix=SCALAR
# RUN: tilefoundry analyze %s:VectorCoordinate | filecheck %s --check-prefix=VECTOR
# RUN: not as_script %s:UnboundCoordinate 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s:InnerCoordinate | filecheck %s --check-prefix=INNER
# RUN: evaluate %s:CoordinateByPlacement %s:Reference

# SCALAR: result = {{[a-z_][a-z_0-9]*}}.t  # Tensor[(), "i64", ((), ()) @ {{\{[a-z_][a-z_0-9]*}}.t @ V()}, "umat"]{{$}}
# INNER: result = {{[a-z_][a-z_0-9]*}}.t  # Tensor[(), "i64", ShardLayout( layout=Layout((), ()), attrs=(V(),), mesh={{[a-z_][a-z_0-9]*}}, ), "umat"]{{$}}
# VECTOR: result = tf.meshcoord((0,), mesh={{[a-z_][a-z_0-9]*}})  # Tensor[(1,), "i64", ((1,), (0,)) @ {{\{[a-z_][a-z_0-9]*}}.t @ V()}, "umat"]{{$}}
# UNBOUND: {{^}}VerifyError: {{.*}}MeshCoord.mesh must be bound by the current mesh scope

"""Mesh coordinates are i64 UMAT values that vary on the axes they read."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_CTA = Topology("cta", 2)
_THREAD = Topology("thread", 4)
_THREADS = Mesh((_THREAD,), layout=(4,), names=("t",))
_TARGET = cpu.Target()

@module(entry="run", target=_TARGET)
class ScalarCoordinate:
    @func
    def run():
        with Mesh((_THREAD,), layout=(4,), names=("t",)) as threads:
            result = threads.t
            return result

@module(entry="run", target=_TARGET)
class VectorCoordinate:
    @func
    def run():
        with Mesh((_THREAD,), layout=(4,), names=("t",)) as threads:
            result = tf.meshcoord((0,), mesh=threads)
            return result

@module(entry="run", target=_TARGET)
class UnboundCoordinate:
    threads = _THREADS

    @func
    def run():
        return threads.t

@module(entry="run", target=_TARGET)
class InnerCoordinate:
    @func
    def run():
        with Mesh((_CTA,), layout=(2,), names=("c",)) as cta:
            with Mesh((_THREAD,), layout=(4,), names=("t",)) as threads:
                result = threads.t
                return result

@module(entry="run", target=_TARGET)
class CoordinateByPlacement:
    @func
    def run():
        with Mesh((_THREAD,), layout=(4,), names=("t",)) as threads:
            labels = tf.arange(Tensor[(4,), "i64"], start=2)
            local_label = tf.local(tf.reshard(labels, (4 @ threads.t,)))
            positions = tf.arange(Tensor[(4,), "i64"])
            own_slot = positions == threads.t
            values = tf.where(own_slot, local_label, 0)
            contribution = tf.bitcast(values, (4,) @ {threads.t @ P("sum")})
            return tf.reshard(contribution, (4,))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run():
        return tf.arange(Tensor[(4,), "i64"], start=2)
