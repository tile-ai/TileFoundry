# RUN: roundtrip %s:Aligned
# RUN: not as_script %s:Unaligned 2>&1 | filecheck %s
# CHECK: {{^}}VerifyError: ScheduleOp: T.copy_async_tensor {{.*}} swizzle=SW64, swizzle_base=3, offset=32,
# CHECK-NEXT: dst: could not satisfy swizzle in {TmaSwizzle.NONE} | (offset * (Bits('dtype1') // 8) % 128 == 0)

"""The offset in a SW64 shared-memory layout is measured in elements."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_THREAD = Topology("thread", 32)
_TARGET = cuda.Target("nvidia.h200_sxm")
_SWIZZLE = Swizzle(2, 3, 3)
_BOX = Layout((8, 32), (32, 1))


@module(entry="run", target=_TARGET, topologies=(_THREAD,))
class Aligned:
    @func
    def run(
        src: Tensor[(8, 32), "bf16"],
        dst0: Tensor[(8, 32), "bf16", ComposedLayout(_SWIZZLE, 0, _BOX), "smem"],
        dst64: Tensor[(8, 32), "bf16", ComposedLayout(_SWIZZLE, 64, _BOX), "smem"],
        dst256: Tensor[(8, 32), "bf16", ComposedLayout(_SWIZZLE, 256, _BOX), "smem"],
    ):
        with Mesh(("thread",), layout=(32,)):
            a = tf.schedule((src, dst0), op=T.copy_async_tensor())
            b = tf.schedule((src, dst64), op=T.copy_async_tensor())
            c = tf.schedule((src, dst256), op=T.copy_async_tensor())
            return a, b, c


@module(entry="run", target=_TARGET, topologies=(_THREAD,))
class Unaligned:
    @func
    def run(
        src: Tensor[(8, 32), "bf16"],
        dst: Tensor[(8, 32), "bf16", ComposedLayout(_SWIZZLE, 32, _BOX), "smem"],
    ):
        with Mesh(("thread",), layout=(32,)):
            return tf.schedule((src, dst), op=T.copy_async_tensor())
