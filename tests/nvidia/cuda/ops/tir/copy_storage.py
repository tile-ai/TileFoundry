# REQUIRES: sm89
# RUN: roundtrip %s:Hopper
# RUN: execute %s:Hopper %s:Reference --writes b_smem,b_rmem,b_bcast,b_wide,b_narrow
# RUN: execute %s:Ada %s:Reference --writes b_smem,b_rmem,b_bcast,b_wide,b_narrow

"""Copy aligned and misaligned windows across storage boundaries on Hopper and Ada.

The misaligned windows begin 4 or 8 bytes into an aligned row.
"""

from __future__ import annotations

from tests.core.ir.Inputs.layouts import split_pairs, split_rows, split_short_rows
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_WIDE = 128 * 4
_BROADCAST = 32 * 4
_NARROW = 128 * 2


def _program(target):
    """Each CTA advances zero, one, or two floats inside an aligned row of the backing tensor."""
    @module(entry="copy_storage_host", target=target, topologies=(Topology("cta", 3), Topology("thread", 128)))
    class CopyStorageAtOffsets:
        """Each CTA copies windows starting at a different offset into global memory."""

        @prim_func(target=target)
        def copy_storage_device(
            a_smem: Tensor[(3, _WIDE + 4), "f32"],
            b_smem: Tensor[(3, _WIDE + 4), "f32"],
            a_rmem: Tensor[(3, _WIDE + 4), "f32"],
            b_rmem: Tensor[(3, _WIDE + 4), "f32"],
            a_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
            b_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
            a_wide: Tensor[(3, _WIDE + 4), "f32"],
            b_wide: Tensor[(3, _WIDE + 4), "f32"],
            a_narrow: Tensor[(3, _NARROW + 4), "f32"],
            b_narrow: Tensor[(3, _NARROW + 4), "f32"],
        ):
            with Mesh(("cta",), layout=(3,), names=("i",)) as batch:
                start = batch.i
                with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
                    smem_src = T.tensor_view(T.ptr_of(a_smem[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    smem_dst = T.tensor_view(T.ptr_of(b_smem[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    smem_tile = T.alloc_tensor(Tensor[(128, 4), "f32", split_rows(m), "smem"])
                    T.copy(smem_src, smem_tile)
                    T.sync(m)
                    T.copy(smem_tile, smem_dst)
                    rmem_src = T.tensor_view(T.ptr_of(a_rmem[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    rmem_dst = T.tensor_view(T.ptr_of(b_rmem[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    rmem_tile = T.alloc_tensor(Tensor[(128, 4), "f32", split_rows(m), "smem"])
                    rmem_frag = T.alloc_tensor(Tensor[(128, 4), "f32", split_rows(m), "rmem"])
                    T.copy(rmem_src, rmem_tile)
                    T.sync(m)
                    T.copy(rmem_tile, rmem_frag)
                    T.copy(rmem_frag, rmem_dst)
                    wide_src = T.tensor_view(T.ptr_of(a_wide[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    wide_dst = T.tensor_view(T.ptr_of(b_wide[batch.i:batch.i + 1, start:start + 1]), layout=split_rows(m), shape=(128, 4))
                    wide_frag = T.alloc_tensor(Tensor[(128, 4), "f32", split_rows(m), "rmem"])
                    T.copy(wide_src, wide_frag)
                    T.copy(wide_frag, wide_dst)
                    narrow_src = T.tensor_view(T.ptr_of(a_narrow[batch.i:batch.i + 1, start:start + 1]), layout=split_pairs(m), shape=(128, 2))
                    narrow_dst = T.tensor_view(T.ptr_of(b_narrow[batch.i:batch.i + 1, start:start + 1]), layout=split_pairs(m), shape=(128, 2))
                    narrow_frag = T.alloc_tensor(Tensor[(128, 2), "f32", split_pairs(m), "rmem"])
                    T.copy(narrow_src, narrow_frag)
                    T.copy(narrow_frag, narrow_dst)
                with Mesh((Topology("thread", 32),), Layout(shape=(32,), strides=(1,)), ("t",)) as mb:
                    bcast_src = T.tensor_view(T.ptr_of(a_bcast[batch.i:batch.i + 1, start:start + 1]), layout=split_short_rows(mb), shape=(32, 4))
                    bcast_dst = T.tensor_view(T.ptr_of(b_bcast[batch.i:batch.i + 1, start:start + 1]), layout=split_short_rows(mb), shape=(32, 4))
                    bcast_frag = T.alloc_tensor(Tensor[(32, 4), "f32", split_short_rows(mb), "rmem"])
                    T.copy(bcast_src, bcast_frag)
                    T.copy(bcast_frag, bcast_dst)

        @prim_func(target=cpu.Target())
        def copy_storage_host(
            a_smem: Tensor[(3, _WIDE + 4), "f32"],
            b_smem: Tensor[(3, _WIDE + 4), "f32"],
            a_rmem: Tensor[(3, _WIDE + 4), "f32"],
            b_rmem: Tensor[(3, _WIDE + 4), "f32"],
            a_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
            b_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
            a_wide: Tensor[(3, _WIDE + 4), "f32"],
            b_wide: Tensor[(3, _WIDE + 4), "f32"],
            a_narrow: Tensor[(3, _NARROW + 4), "f32"],
            b_narrow: Tensor[(3, _NARROW + 4), "f32"],
        ):
            launch(
                copy_storage_device,
                a_smem,
                b_smem,
                a_rmem,
                b_rmem,
                a_bcast,
                b_bcast,
                a_wide,
                b_wide,
                a_narrow,
                b_narrow,
                grid=(3, 1, 1),
                block=(128, 1, 1),
            )

    return CopyStorageAtOffsets


Hopper = _program(cuda.Target("nvidia.h200_sxm"))
Ada = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def wide(a: Tensor[(3, _WIDE + 4), "f32"], b: Tensor[(3, _WIDE + 4), "f32"]):
        aligned = tf.concat((a[0:1, :_WIDE], b[0:1, _WIDE:]), axis=1)
        one = tf.concat((b[1:2, :1], a[1:2, 1:_WIDE + 1], b[1:2, _WIDE + 1:]), axis=1)
        two = tf.concat((b[2:3, :2], a[2:3, 2:_WIDE + 2], b[2:3, _WIDE + 2:]), axis=1)
        return tf.concat((aligned, one, two), axis=0)

    @func
    def broadcast(a: Tensor[(3, _BROADCAST + 4), "f32"], b: Tensor[(3, _BROADCAST + 4), "f32"]):
        aligned = tf.concat((a[0:1, :_BROADCAST], b[0:1, _BROADCAST:]), axis=1)
        one = tf.concat((b[1:2, :1], a[1:2, 1:_BROADCAST + 1], b[1:2, _BROADCAST + 1:]), axis=1)
        two = tf.concat((b[2:3, :2], a[2:3, 2:_BROADCAST + 2], b[2:3, _BROADCAST + 2:]), axis=1)
        return tf.concat((aligned, one, two), axis=0)

    @func
    def narrow(a: Tensor[(3, _NARROW + 4), "f32"], b: Tensor[(3, _NARROW + 4), "f32"]):
        aligned = tf.concat((a[0:1, :_NARROW], b[0:1, _NARROW:]), axis=1)
        one = tf.concat((b[1:2, :1], a[1:2, 1:_NARROW + 1], b[1:2, _NARROW + 1:]), axis=1)
        two = tf.concat((b[2:3, :2], a[2:3, 2:_NARROW + 2], b[2:3, _NARROW + 2:]), axis=1)
        return tf.concat((aligned, one, two), axis=0)

    @func
    def run(
        a_smem: Tensor[(3, _WIDE + 4), "f32"],
        b_smem: Tensor[(3, _WIDE + 4), "f32"],
        a_rmem: Tensor[(3, _WIDE + 4), "f32"],
        b_rmem: Tensor[(3, _WIDE + 4), "f32"],
        a_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
        b_bcast: Tensor[(3, _BROADCAST + 4), "f32"],
        a_wide: Tensor[(3, _WIDE + 4), "f32"],
        b_wide: Tensor[(3, _WIDE + 4), "f32"],
        a_narrow: Tensor[(3, _NARROW + 4), "f32"],
        b_narrow: Tensor[(3, _NARROW + 4), "f32"],
    ):
        return (
            wide(a_smem, b_smem),
            wide(a_rmem, b_rmem),
            broadcast(a_bcast, b_bcast),
            wide(a_wide, b_wide),
            narrow(a_narrow, b_narrow),
        )
