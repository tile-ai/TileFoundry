# RUN: roundtrip %s:SameStorageDynamicBareAxisSharedEngine
# RUN: tilefoundry analyze %s:SameStorageDynamicBareAxisSharedEngine --dim seq_len=3 | filecheck %s --check-prefix=TYPE2

# TYPE2: result =
# TYPE2: # Tensor[(1, 3, 32, 128), "f32", ShardLayout( layout=Layout((1, 3, 32, 128), (0, 4096, 128, 1)), attrs=(S(2),), mesh=Mesh((Topology("cta", 8),), layout=(8,)), )]{{$}}
# TYPE2-NEXT: return result



# RUN: not as_script %s:DestinationUmatRejected 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: tilefoundry analyze %s:LowToHighSugarMaterializesShared | filecheck %s --check-prefix=TYPE1
# RUN: not as_script %s:StorageChangeWithoutLayoutErrors 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: tilefoundry analyze %s:UnmaterializedToHighSugarMaterializesShared | filecheck %s --check-prefix=TYPE4


# ERROR0: {{^}}VerifyError: {{.*}}{{unmaterialized}}
# TYPE1: result =
# TYPE1: # Tensor[(4, 64), "f32", ShardLayout( layout=Layout((4, 64), (64, 1)), attrs=(S(0),), mesh=Mesh((Topology("thread", 4),), layout=(4,), names=("w",)), )]{{$}}
# TYPE1-NEXT: return result
# ERROR3: {{^}}VerifyError: {{.*}}{{storage change requires}}
# TYPE4: result =
# TYPE4: # Tensor[(4, 64), "f32", ShardLayout( layout=Layout((4, 64), (64, 1)), attrs=(S(0),), mesh=Mesh((Topology("thread", 4),), layout=(4,), names=("w",)), )]{{$}}
# TYPE4-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

SameStorageDynamicBareAxisSharedEngine_seq_len = DimVar('seq_len', 1, 3)


@module(entry='run', target=cpu.Target())
class DestinationUmatRejected:

    @func
    def run(x0: Tensor[(1, 1536), 'f32']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((1, 8, 192), (1, 1, 1)), attrs=(), mesh=Mesh((Topology('cta', 128),), layout=(128,), names=('g',))), storage='umat')
        return result


@module(entry='run', target=cpu.Target())
class LowToHighSugarMaterializesShared:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('w',))

    @func
    def run(x0: Tensor[(4, 64), 'f32', ((4 @ thread.w, 64), (0, 1)), 'rmem']):
        result = tf.reshard(x0, layout=(4 @ thread.w, 64), storage='gmem')
        return result


@module(entry='run', target=cpu.Target())
class SameStorageDynamicBareAxisSharedEngine:

    @func
    def run(x0: Tensor[(1, SameStorageDynamicBareAxisSharedEngine_seq_len, 32, 128), 'f32']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((1, SameStorageDynamicBareAxisSharedEngine_seq_len, 32, 128), (0, 4096, 128, 1)), attrs=(S(2),), mesh=Mesh((Topology('cta', 8),), layout=(8,))))
        return result


@module(entry='run', target=cpu.Target())
class StorageChangeWithoutLayoutErrors:

    @func
    def run(x0: Tensor[(1, 1536), 'f32']):
        result = tf.reshard(x0, storage='rmem')
        return result


@module(entry='run', target=cpu.Target())
class UnmaterializedToHighSugarMaterializesShared:

    @func
    def run(x0: Tensor[(4, 64), 'f32', 'umat']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 64), (64, 1)), attrs=(S(0),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('w',))), storage='gmem')
        return result
