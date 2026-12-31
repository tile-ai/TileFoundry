# RUN: not as_script %s:RejectsInvalidAsyncCopyDtypeMismatch0 2>&1 | filecheck %s --check-prefix=REFUSED0
# RUN: not as_script %s:RejectsInvalidAsyncCopyNegativeWait0 2>&1 | filecheck %s --check-prefix=REFUSED1
# RUN: not as_script %s:RejectsInvalidAsyncCopyNonGmemSource0 2>&1 | filecheck %s --check-prefix=REFUSED2
# RUN: not as_script %s:RejectsInvalidAsyncCopyNonSmemDestination0 2>&1 | filecheck %s --check-prefix=REFUSED3

# REFUSED0: {{^}}IRError: CopyAsync: T.copy_async
# REFUSED0: {{reads src.dtype = dst.dtype}}
# REFUSED0: at {{.*}}/copy_async_type_errors.py:{{[0-9]+}}:{{[0-9]+}}
# REFUSED1: {{^}}IRError:
# REFUSED1: {{could not satisfy wait_groups >= 0}}
# REFUSED2: {{^}}IRError:
# REFUSED2: {{src: smem does not match gmem}}
# REFUSED3: {{^}}IRError:
# REFUSED3: {{dst: gmem does not match smem}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class RejectsInvalidAsyncCopyDtypeMismatch0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(src: Tensor[(128, 4), "f16"], dst: Tensor[(128, 4), "f32", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async(src, dst)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class RejectsInvalidAsyncCopyNegativeWait0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn():
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.cp_async_wait(n=-1)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class RejectsInvalidAsyncCopyNonGmemSource0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(src: Tensor[(128, 4), "f32", "smem"], dst: Tensor[(128, 4), "f32", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async(src, dst)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class RejectsInvalidAsyncCopyNonSmemDestination0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(src: Tensor[(128, 4), "f32"], dst: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async(src, dst)
        return
