# RUN: not as_script %s:PlainShapes 2>&1 | filecheck %s --check-prefix=SHAPE
# RUN: not as_script %s:RowsOntoLine 2>&1 | filecheck %s --check-prefix=SHAPE
# RUN: not as_script %s:LineOntoRows 2>&1 | filecheck %s --check-prefix=SHAPE
# RUN: roundtrip %s:HostSame
# RUN: not as_script %s:HostShape 2>&1 | filecheck %s --check-prefix=SHAPE
# RUN: not as_script %s:HostDtype 2>&1 | filecheck %s --check-prefix=DTYPE
# SHAPE: {{^}}IRError: Copy: T.copy
# SHAPE: reads src.shape = dst.shape
# SHAPE: at {{.*}}/copy_same_shape.py:{{[0-9]+}}:{{[0-9]+}}
# DTYPE: {{^}}IRError: Copy: T.copy
# DTYPE: reads src.dtype = dst.dtype
# DTYPE: at {{.*}}/copy_same_shape.py:{{[0-9]+}}:{{[0-9]+}}

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

GPU = cuda.Target("nvidia.h200_sxm")

THREADS = Mesh((Topology("thread", 32),), Layout((32,), (1,)), ("t",))
BUFFER = ShardLayout(Layout((8,), (1,)), (Broadcast(),), THREADS)


@module(entry="copy", target=GPU, topologies=(Topology("thread", 32),))
class PlainShapes:
    @prim_func(target=GPU)
    def copy(src: Tensor[(4,), "f32", Layout((4,), (1,)), "rmem"], dst: Tensor[(8,), "f32", Layout((8,), (1,)), "rmem"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,)), ("t",)) as _t:
            T.copy(src, dst)


@module(entry="copy", target=GPU, topologies=(Topology("thread", 32),))
class RowsOntoLine:
    @prim_func(target=GPU)
    def copy(src: Tensor[(2, 4), "f32", BUFFER, "rmem"], dst: Tensor[(8,), "f32", BUFFER, "rmem"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,)), ("t",)) as _t:
            T.copy(src, dst)


@module(entry="copy", target=GPU, topologies=(Topology("thread", 32),))
class LineOntoRows:
    @prim_func(target=GPU)
    def copy(src: Tensor[(8,), "f32", BUFFER, "rmem"], dst: Tensor[(2, 4), "f32", BUFFER, "rmem"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,)), ("t",)) as _t:
            T.copy(src, dst)


@module(entry="copy", target=cpu.Target())
class HostSame:
    @prim_func(target=cpu.Target())
    def copy(src: Tensor[(2, 4), "bool", None, "host"], dst: Tensor[(2, 4), "bool", None, "host"]):
        T.copy(src, dst)


@module(entry="copy", target=cpu.Target())
class HostShape:
    @prim_func(target=cpu.Target())
    def copy(src: Tensor[(2, 4), "bool", None, "host"], dst: Tensor[(8,), "bool", None, "host"]):
        T.copy(src, dst)


@module(entry="copy", target=cpu.Target())
class HostDtype:
    @prim_func(target=cpu.Target())
    def copy(src: Tensor[(2, 4), "bool", None, "host"], dst: Tensor[(2, 4), "i8", None, "host"]):
        T.copy(src, dst)
