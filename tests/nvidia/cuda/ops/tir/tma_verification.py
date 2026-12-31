# RUN: roundtrip %s:TmaAcceptsGmemToSmem0
# RUN: roundtrip %s:TmaAdmitsOffGrainTransfer1Dtype10
# RUN: roundtrip %s:TmaAdmitsOffGrainTransfer5Dtype00
# RUN: roundtrip %s:TmaAdmitsOffGrainTransfer7Dtype20
# RUN: not as_script %s:TmaRefusesDtypeChange0 2>&1 | filecheck %s --check-prefix=REFUSED4
# RUN: not as_script %s:TmaRefusesGmemBarrier0 2>&1 | filecheck %s --check-prefix=REFUSED5
# RUN: not as_script %s:TmaRefusesShapeChange0 2>&1 | filecheck %s --check-prefix=REFUSED6
# RUN: not as_script %s:TmaRefusesWrongDirection0 2>&1 | filecheck %s --check-prefix=REFUSED7
# RUN: not as_script %s:TmaRefusesWrongDirection1 2>&1 | filecheck %s --check-prefix=REFUSED8

# REFUSED4: {{^}}VerifyError:
# REFUSED4: {{reads src.dtype = dst.dtype}}
# REFUSED5: {{^}}VerifyError:
# REFUSED5: {{barrier: gmem does not match smem}}
# REFUSED6: {{^}}VerifyError:
# REFUSED6: {{reads src.shape = dst.shape}}
# REFUSED7: {{^}}VerifyError:
# REFUSED7: {{src: smem does not match gmem}}
# REFUSED8: {{^}}VerifyError:
# REFUSED8: {{dst: gmem does not match smem}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaAcceptsGmemToSmem0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(8,), "f32"], dst: Tensor[(8,), "f32", "smem"], bar: Tensor[(1,), "i64", "smem"]
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaAdmitsOffGrainTransfer1Dtype10:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(1,), "f32"], dst: Tensor[(1,), "f32", "smem"], bar: Tensor[(1,), "i64", "smem"]
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaAdmitsOffGrainTransfer5Dtype00:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(5,), "f32"], dst: Tensor[(5,), "f32", "smem"], bar: Tensor[(1,), "i64", "smem"]
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaAdmitsOffGrainTransfer7Dtype20:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(7,), "bf16"],
        dst: Tensor[(7,), "bf16", "smem"],
        bar: Tensor[(1,), "i64", "smem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaRefusesDtypeChange0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(8,), "f32"],
        dst: Tensor[(8,), "bf16", "smem"],
        bar: Tensor[(1,), "i64", "smem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaRefusesGmemBarrier0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(src: Tensor[(8,), "f32"], dst: Tensor[(8,), "f32", "smem"], bar: Tensor[(1,), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaRefusesShapeChange0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(8,), "f32"], dst: Tensor[(4,), "f32", "smem"], bar: Tensor[(1,), "i64", "smem"]
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaRefusesWrongDirection0:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(
        src: Tensor[(8,), "f32", "smem"],
        dst: Tensor[(8,), "f32", "smem"],
        bar: Tensor[(1,), "i64", "smem"],
    ):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return


@module(entry="fn", target=cuda.Target("nvidia.h200_sxm"))
class TmaRefusesWrongDirection1:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def fn(src: Tensor[(8,), "f32"], dst: Tensor[(8,), "f32"], bar: Tensor[(1,), "i64", "smem"]):
        with Mesh((Topology("thread", 32),), layout=(32,)) as thread:
            T.copy_async_bulk(src, dst, bar)
        return
