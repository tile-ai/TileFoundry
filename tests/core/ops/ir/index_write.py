# RUN: roundtrip %s:TestSplitOffDimKeepsTheDestinationLayoutIndexadd0
# RUN: evaluate %s:TestSplitOffDimKeepsTheDestinationLayoutIndexadd0 %s:IndexAddColumnsReference
# RUN: evaluate %s:TestSplitOffDimKeepsTheDestinationLayoutIndexcopy0 %s:IndexCopyColumnsReference
# RUN: tilefoundry analyze %s:TestAPlainTableTakesBroadcastRowsIndexadd0 | filecheck %s --check-prefix=API0
# RUN: tilefoundry analyze %s:TestAPlainTableTakesBroadcastRowsIndexcopy0 | filecheck %s --check-prefix=API1
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedDstOnDimIndexadd0 2>&1 | filecheck %s --check-prefix=API2
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedDstOnDimIndexcopy0 2>&1 | filecheck %s --check-prefix=API3
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedIndexIndexadd0 2>&1 | filecheck %s --check-prefix=API4
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedIndexIndexcopy0 2>&1 | filecheck %s --check-prefix=API5
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedSrcOnDimIndexadd0 2>&1 | filecheck %s --check-prefix=API6
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedSrcOnDimIndexcopy0 2>&1 | filecheck %s --check-prefix=API7
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedSrcUnlikeDstIndexadd0 2>&1 | filecheck %s --check-prefix=API8
# RUN: not as_script %s:TestASplitTheIndexValuesDecideIsRefusedSrcUnlikeDstIndexcopy0 2>&1 | filecheck %s --check-prefix=API9
# RUN: tilefoundry analyze %s:TestSplitOffDimKeepsTheDestinationLayoutIndexadd0 | filecheck %s --check-prefix=API10
# RUN: tilefoundry analyze %s:TestSplitOffDimKeepsTheDestinationLayoutIndexcopy0 | filecheck %s --check-prefix=API11

# API0: result =
# API0: # Tensor[(5, 6), "f32"]{{$}}
# API0-NEXT: return result
# API1: result =
# API1: # Tensor[(5, 6), "f32"]{{$}}
# API1-NEXT: return result
# API2: {{^}}VerifyError: {{IndexAdd: dst is Split on dim 0}}
# API3: {{^}}VerifyError: {{IndexCopy: dst is Split on dim 0}}
# API4: {{^}}VerifyError: {{IndexAdd: index is Split on dim 0}}
# API5: {{^}}VerifyError: {{IndexCopy: index is Split on dim 0}}
# API6: {{^}}VerifyError: {{IndexAdd: src is Split on dim 0}}
# API7: {{^}}VerifyError: {{IndexCopy: src is Split on dim 0}}
# API8: {{^}}VerifyError: {{IndexAdd: src must be split on the axes dst is}}
# API9: {{^}}VerifyError: {{IndexCopy: src must be split on the axes dst is}}
# API10: result =
# API10: # Tensor[(5, 6), "f32", ShardLayout( layout=Layout((5, 2, 3), (6, 3, 1)), attrs=(S(1),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",)), )]{{$}}
# API10-NEXT: return result
# API11: result =
# API11: # Tensor[(5, 6), "f32", ShardLayout( layout=Layout((5, 2, 3), (6, 3, 1)), attrs=(S(1),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("shard",)), )]{{$}}
# API11-NEXT: return result

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class TestAPlainTableTakesBroadcastRowsIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32'], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestAPlainTableTakesBroadcastRowsIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32'], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedDstOnDimIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(6, 6), 'f32', (2 @ gpu.shard, 3, 6)], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedDstOnDimIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(6, 6), 'f32', (2 @ gpu.shard, 3, 6)], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedIndexIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', ShardLayout(layout=Layout((5, 6), (6, 1)), attrs=(B(),), mesh=gpu)], x1: Tensor[(4,), 'i64', (2 @ gpu.shard, 2)], x2: Tensor[(4, 6), 'f32', ShardLayout(layout=Layout((4, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedIndexIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', ShardLayout(layout=Layout((5, 6), (6, 1)), attrs=(B(),), mesh=gpu)], x1: Tensor[(4,), 'i64', (2 @ gpu.shard, 2)], x2: Tensor[(4, 6), 'f32', ShardLayout(layout=Layout((4, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedSrcOnDimIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', ShardLayout(layout=Layout((5, 6), (6, 1)), attrs=(B(),), mesh=gpu)], x1: Tensor[(4,), 'i64', ShardLayout(layout=Layout((4,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(4, 6), 'f32', (2 @ gpu.shard, 2, 6)]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedSrcOnDimIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', ShardLayout(layout=Layout((5, 6), (6, 1)), attrs=(B(),), mesh=gpu)], x1: Tensor[(4,), 'i64', ShardLayout(layout=Layout((4,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(4, 6), 'f32', (2 @ gpu.shard, 2, 6)]):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedSrcUnlikeDstIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', (5, 2 @ gpu.shard, 3)], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestASplitTheIndexValuesDecideIsRefusedSrcUnlikeDstIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(x0: Tensor[(5, 6), 'f32', (5, 2 @ gpu.shard, 3)], x1: Tensor[(3,), 'i64', ShardLayout(layout=Layout((3,), (1,)), attrs=(B(),), mesh=gpu)], x2: Tensor[(3, 6), 'f32', ShardLayout(layout=Layout((3, 6), (6, 1)), attrs=(B(),), mesh=gpu)]):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class TestSplitOffDimKeepsTheDestinationLayoutIndexadd0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(table: Tensor[(5, 6), 'f32', (5, 2 @ gpu.shard, 3)], rows: Tensor[(3, 6), 'f32', (3, 2 @ gpu.shard, 3)]):
        zero = tf.zeros(Tensor[(), "i64"])
        index = tf.stack((tf.full_like(zero, value=4), zero, tf.full_like(zero, value=2)), axis=0)
        result = tf.index_add(table, index, rows)
        return result


@module(entry='run', target=cpu.Target())
class TestSplitOffDimKeepsTheDestinationLayoutIndexcopy0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('shard',))

    @func
    def run(table: Tensor[(5, 6), 'f32', (5, 2 @ gpu.shard, 3)], rows: Tensor[(3, 6), 'f32', (3, 2 @ gpu.shard, 3)]):
        zero = tf.zeros(Tensor[(), "i64"])
        index = tf.stack((tf.full_like(zero, value=4), zero, tf.full_like(zero, value=2)), axis=0)
        result = tf.index_copy(table, index, rows)
        return result


@module(entry="run", target=cpu.Target())
class IndexAddColumnsReference:
    @func
    def run(table: Tensor[(5, 6), "f32"], rows: Tensor[(3, 6), "f32"]):
        zero = tf.zeros(Tensor[(1, 6), "f32"])
        updates = tf.concat((rows[1:2, :], zero, rows[2:3, :], zero, rows[0:1, :]), axis=0)
        return table + updates


@module(entry="run", target=cpu.Target())
class IndexCopyColumnsReference:
    @func
    def run(table: Tensor[(5, 6), "f32"], rows: Tensor[(3, 6), "f32"]):
        return tf.concat((rows[1:2, :], table[1:2, :], rows[2:3, :], table[3:4, :], rows[0:1, :]), axis=0)
