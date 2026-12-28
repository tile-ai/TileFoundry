# RUN: tilefoundry analyze %s:TestBroadcastFallbackKeepsShardMismatch0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestBroadcastFallbackKeepsShardMismatch1 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestLowerRankSplitRightAligns0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestLowerRankSplitRightAligns1 | filecheck %s --check-prefix=LAYOUT3

# LAYOUT0: result =
# LAYOUT0: # Tensor[(1, 1, 16, 4, 128), "{{[^"\n]+}}"]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[(1, 1, 16, 4, 128), "{{[^"\n]+}}"]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(4, 8), {{.*}}attrs=(S(1),),{{.*}}]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[(4, 8), {{.*}}attrs=(S(1),),{{.*}}]{{$}}
# LAYOUT3-NEXT: return result

# RUN: not as_script %s:TestBroadcastFallbackKeepsShardMismatch2 2>&1 | filecheck %s --check-prefix=API0

# API0: {{^}}VerifyError: {{.*}}{{incompatible}}

# RUN: tilefoundry analyze %s:AddPartialMaxBroadcastPasses | filecheck %s --check-prefix=TYPE2
# RUN: not as_script %s:AddPartialMaxPartialMaxErrors 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:AddPartialSumBroadcastErrors 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: tilefoundry analyze %s:AddPartialSumPartialSumPasses | filecheck %s --check-prefix=TYPE5
# RUN: not as_script %s:ConflictingConcreteStorage 2>&1 | filecheck %s --check-prefix=ERROR6
# RUN: tilefoundry analyze %s:DifferentRankBroadcast | filecheck %s --check-prefix=TYPE7
# RUN: tilefoundry analyze %s:EmptyAxis | filecheck %s --check-prefix=TYPE8
# RUN: not as_script %s:MulPartialMaxBroadcastErrors 2>&1 | filecheck %s --check-prefix=ERROR9
# RUN: tilefoundry analyze %s:MulPartialSumBroadcastPasses | filecheck %s --check-prefix=TYPE10
# RUN: not as_script %s:PartialSumDifferentMeshAxesErrors 2>&1 | filecheck %s --check-prefix=ERROR11
# RUN: not as_script %s:SubPartialSumBroadcastErrors 2>&1 | filecheck %s --check-prefix=ERROR12
# RUN: tilefoundry analyze %s:UnmaterializedAbstainsFromStorage | filecheck %s --check-prefix=TYPE13


# TYPE2: result =
# TYPE2: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("max"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE2-NEXT: return result
# ERROR3: {{^}}VerifyError: {{.*}}{{do not commute}}
# ERROR4: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE5: result =
# TYPE5: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE5-NEXT: return result
# ERROR6: {{^}}VerifyError: {{.*}}{{conflicting storage}}
# TYPE7: result =
# TYPE7: # Tensor[(4, 8), "f32"]{{$}}
# TYPE7-NEXT: return result
# TYPE8: result =
# TYPE8: # Tensor[(1, 0, 8), "f32"]{{$}}
# TYPE8-NEXT: return result
# ERROR9: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE10: result =
# TYPE10: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE10-NEXT: return result
# ERROR11: {{^}}VerifyError: {{.*}}{{mesh axis 0}}
# ERROR12: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE13: result =
# TYPE13: # Tensor[(4, 8), "f32", "rmem"]{{$}}
# TYPE13-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AddPartialMaxBroadcastPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}], x1: Tensor[(16, 8), 'f32']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class AddPartialMaxPartialMaxErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}], x1: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class AddPartialSumBroadcastErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(16, 8), 'f32']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class AddPartialSumPartialSumPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class ConflictingConcreteStorage:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(4, 8), 'f32', 'rmem']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class DifferentRankBroadcast:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class EmptyAxis:

    @func
    def run(x0: Tensor[(1, 0, 8), 'f32'], x1: Tensor[(8,), 'f32']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class MulPartialMaxBroadcastErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}], x1: Tensor[(16, 8), 'f32']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class MulPartialSumBroadcastPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(16, 8), 'f32']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumDifferentMeshAxesErrors:
    gpu = Mesh((Topology('gpu', 8),), layout=(2, 4), names=('a', 'b'))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.a @ P('sum')}], x1: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.b @ P('sum')}]):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class SubPartialSumBroadcastErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(16, 8), 'f32']):
        result = tf.sub(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class UnmaterializedAbstainsFromStorage:

    @func
    def run(x0: Tensor[(4, 8), 'f32', 'umat'], x1: Tensor[(4, 8), 'f32', 'rmem']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestBroadcastFallbackKeepsShardMismatch2:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (4 @ gpu.g, 4, 8)], x1: Tensor[(16, 8), 'f32', (16, 4 @ gpu.g, 2)]):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestBroadcastFallbackKeepsShardMismatch0:

    @func
    def run(x0: Tensor[(1, 1, 16, 1, 128), 'f32'], x1: Tensor[(1, 1, 16, 4, 128), 'f32']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestBroadcastFallbackKeepsShardMismatch1:

    @func
    def run(x0: Tensor[(1, 1, 16, 1, 128), 'f32'], x1: Tensor[(1, 1, 16, 4, 128), 'f32']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestLowerRankSplitRightAligns0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32', (4 @ gpu.g, 2)]):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestLowerRankSplitRightAligns1:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8,), 'f32', (4 @ gpu.g, 2)], x1: Tensor[(4, 8), 'f32']):
        result = tf.add(x0, x1)
        return result
