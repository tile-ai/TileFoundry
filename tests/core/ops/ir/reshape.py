# RUN: tilefoundry analyze %s:ReshapeReshardKeepsSplitUnaliased | filecheck %s --check-prefix=UNALIASED
# RUN: tilefoundry analyze %s:BroadcastReshapeReshardCommute | filecheck %s --check-prefix=COMMUTE

# UNALIASED: reshaped = tf.reshape
# UNALIASED-SAME: # Tensor[(32, 128), {{.*}}layout=Layout((4, 8, 128), {{.*}}), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), {{.*}}]{{$}}
# UNALIASED: resharded = tf.reshard
# UNALIASED: # Tensor[(32, 128), {{.*}}layout=Layout((4, 8, 128), ({{[0-9]+}}, {{[1-9][0-9]*}}, {{[1-9][0-9]*}})), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), {{.*}}]{{$}}
# COMMUTE: placed_first = tf.reshape{{.*}}  # [[TYPE:Tensor\[[^\n]+\x5d]]{{$}}
# COMMUTE: reshaped_first = tf.reshard
# COMMUTE: # [[TYPE]]{{$}}

# RUN: tilefoundry analyze %s:TestViewReshapeDerivesCOrderCompact0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestViewReshapeDerivesCOrderCompact1 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestViewReshapeDerivesCOrderWindowUnitAxes0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestViewReshapeDerivesCOrderWindowUnitAxes1 | filecheck %s --check-prefix=LAYOUT3
# RUN: tilefoundry analyze %s:TestNoncontiguousReshapeUsesDefaultStrides0 | filecheck %s --check-prefix=LAYOUT4
# RUN: tilefoundry analyze %s:TestReshapeMergeKeepsSplit0 | filecheck %s --check-prefix=LAYOUT5
# RUN: tilefoundry analyze %s:TestSplitRemapsPartialCarries0 | filecheck %s --check-prefix=LAYOUT6
# RUN: tilefoundry analyze %s:TestReshapeSplitDividesShard0 | filecheck %s --check-prefix=LAYOUT7

# LAYOUT0: result =
# LAYOUT0: # Tensor[(8, 16), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[(8, 16), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(64, 576), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[(64, 576), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT3-NEXT: return result
# LAYOUT4: result =
# LAYOUT4: # Tensor[(128,), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT4-NEXT: return result
# LAYOUT5: result =
# LAYOUT5: # Tensor[(128,), "{{[^"\n]+}}", ShardLayout( layout=Layout({{.*}}, {{.*}}), attrs=(S(0),), {{.*}}){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT5-NEXT: return result
# LAYOUT6: result =
# LAYOUT6: # Tensor[(1, 32, 128), "{{[^"\n]+}}", ShardLayout( layout=Layout({{.*}}, {{.*}}), attrs=(S({{[0-9]+}}), P("sum")), {{.*}}){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT6-NEXT: return result
# LAYOUT7: result =
# LAYOUT7: # Tensor[(4, 32), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, {{[0-9, ]+}}), {{.*}}), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), {{.*}}){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT7-NEXT: return result

# RUN: evaluate %s:DynamicAxisInferredValue %s:DynamicAxisInferredValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:StraddleFailsClosed 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:UmatShardingScalarReshape 2>&1 | filecheck %s --check-prefix=ERROR1


# ERROR0: {{^}}VerifyError: {{.*}}{{align}}
# ERROR1: {{^}}VerifyError: {{.*}}{{align}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class StraddleFailsClosed:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(6, 4), 'f32', (2 @ gpu.g, 3, 4)]):
        result = tf.reshape(x0, new_shape=(3, 8))
        return result


@module(entry='run', target=cpu.Target())
class UmatShardingScalarReshape:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4 @ gpu.g, 8), 'umat']):
        result = tf.reshape(x0, new_shape=())
        return result


seq_len = DimVar('seq_len', 1, 4095)


@module(entry='run', target=cpu.Target())
class DynamicAxisInferredValue:

    @func
    def run(x0: Tensor[(1, 6, 8), 'f32']):
        v0 = tf.reshape(x0, new_shape=(1, seq_len, 2, 4))
        return v0


@module(entry='run', target=cpu.Target())
class DynamicAxisInferredValueReference:

    @func
    def run(x0: Tensor[(1, 6, 8), 'f32']):
        return tf.stack((x0[:, :, :4], x0[:, :, 4:8]), axis=2)


@module(entry='run', target=cpu.Target())
class TestViewReshapeDerivesCOrderCompact0:

    @func
    def run(x0: Tensor[(16, 8), 'f32']):
        result = tf.reshape(x0, new_shape=(8, 16))
        return result


@module(entry='run', target=cpu.Target())
class TestViewReshapeDerivesCOrderCompact1:

    @func
    def run(x0: Tensor[(16, 8), 'f32']):
        result = tf.reshape(x0, new_shape=(8, 16))
        return result


@module(entry='run', target=cpu.Target())
class TestViewReshapeDerivesCOrderWindowUnitAxes0:

    @func
    def run(x0: Tensor[(1, 64, 1, 576), 'f32', ((1, 64, 1, 576), (65536, 576, 576, 1))]):
        result = tf.reshape(x0, new_shape=(64, 576))
        return result


@module(entry='run', target=cpu.Target())
class TestViewReshapeDerivesCOrderWindowUnitAxes1:

    @func
    def run(x0: Tensor[(1, 64, 1, 576), 'f32']):
        result = tf.reshape(x0, new_shape=(64, 576))
        return result


@module(entry='run', target=cpu.Target())
class TestNoncontiguousReshapeUsesDefaultStrides0:

    @func
    def run(x0: Tensor[(8, 16), 'f32', ((8, 16), (1, 8))]):
        result = tf.reshape(x0, new_shape=(128,))
        return result


@module(entry='run', target=cpu.Target())
class TestReshapeMergeKeepsSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (4 @ gpu.g, 4, 8)]):
        result = tf.reshape(x0, new_shape=(128,))
        return result


@module(entry='run', target=cpu.Target())
class TestSplitRemapsPartialCarries0:
    gpu = Mesh((Topology('gpu', 4),), layout=(2, 2), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32, 128), 'f32', (2 @ gpu.a, 16, 128) @ {gpu.b @ P('sum')}]):
        result = tf.reshape(x0, new_shape=(1, 32, 128))
        return result


@module(entry='run', target=cpu.Target())
class TestReshapeSplitDividesShard0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (4 @ gpu.g, 4, 8)]):
        result = tf.reshape(x0, new_shape=(4, 32))
        return result


@module(entry="run", target=cpu.Target())
class ReshapeReshardKeepsSplitUnaliased:
    gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))

    @func
    def run(x: Tensor[(4096,), "f32", (4 @ gpu.g, 1024)]):
        reshaped = tf.reshape(x, new_shape=(32, 128))
        resharded = tf.reshard(reshaped, layout=(4 @ gpu.g, 8, 128), storage="rmem")
        return resharded


@module(entry="run", target=cpu.Target())
class BroadcastReshapeReshardCommute:
    gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))

    @func
    def run(x: Tensor[(1, 32, 128), "f32", Layout((1, 32, 128), (4096, 128, 1))]):
        placed = tf.reshard(x, layout=ShardLayout(Layout((1, 32, 128)), (B(),), gpu), storage="smem")
        placed_first = tf.reshape(placed, new_shape=(32, 128))
        reshaped = tf.reshape(x, new_shape=(32, 128))
        reshaped_first = tf.reshard(reshaped, layout=ShardLayout(Layout((32, 128)), (B(),), gpu), storage="smem")
        return placed_first, reshaped_first
