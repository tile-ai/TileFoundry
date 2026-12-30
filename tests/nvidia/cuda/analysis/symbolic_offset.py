# RUN: roundtrip %s:_LiteralStoreOffset
# RUN: tilefoundry analyze %s:_LiteralStoreOffset %t.lit.json --compute-cost --roofline --performance --json --dim seq_len=8192
# RUN: json_facts %t.lit.json | filecheck %s --check-prefix=LITERAL --match-full-lines
# RUN: tilefoundry analyze %s:_SymbolicStoreOffset %t.sym.json --compute-cost --roofline --performance --json --dim seq_len=8192
# RUN: json_facts %t.sym.json | filecheck %s --check-prefix=SYMBOLIC --match-full-lines

# LITERAL: $.functions[0].function_records["compute-cost"].other_ops.integer.per_unit[0] = 2912
# LITERAL: $.functions[0].function_records["compute-cost"].other_ops.integer.total = 372736
# LITERAL: $.functions[0].function_records.performance.timeline.end_ns = 935840
# LITERAL: $.functions[0].function_records.roofline.ideal_ns = 453060
# LITERAL: $.functions[0].function_records.roofline.memory_ns = 398459
# SYMBOLIC: $.functions[0].function_records["compute-cost"].other_ops.integer.per_unit[0] = 3104
# SYMBOLIC: $.functions[0].function_records["compute-cost"].other_ops.integer.total = 397312
# SYMBOLIC: $.functions[0].function_records.performance.timeline.end_ns = 936032
# SYMBOLIC: $.functions[0].function_records.roofline.ideal_ns = 453060
# SYMBOLIC: $.functions[0].function_records.roofline.memory_ns = 398459

"""Literal and symbolic insert-slice destination offsets and their result."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_HIDDEN = 2048
_GRID = 128
_HEAD = 128
_HEADS = 16
_STRIP = 32
_MESH_TILE = 4
_ROW_TILE = 256
_GROUPS = 3
_OUTPUTS = _GROUPS * _STRIP
_SEQ = DimVar("seq_len", 0, 8192)
_H200 = cuda.Target("nvidia.h200_sxm")
_CTA = Topology("cta", _GRID)


@module(entry="project", target=_H200, topologies=(_CTA,))
class _LiteralStoreOffset:
    """The control whose destination window starts at a literal zero."""

    @func
    def project(
        x: Tensor[(_HEADS, _SEQ, _HEAD), "bf16"],
        weight: ConstTensor[(_OUTPUTS, _HIDDEN, _HEAD), "bf16"],
        out: Tensor[(_OUTPUTS, _SEQ, _HEAD), "bf16"],
    ) -> Tensor[(_OUTPUTS, _SEQ, _HEAD), "bf16"]:
        with Mesh(
            ("cta",), layout=(_STRIP, _MESH_TILE), names=("strip", "tile")
        ) as mesh:
            result = out
            for position in tf.tile(_SEQ, _ROW_TILE):
                base = position + 0
                for group in range(_GROUPS):
                    rows = tf.reshard(
                        x[0:1, base : base + _ROW_TILE, :],
                        (1, _ROW_TILE @ mesh.tile, _HEAD),
                        "smem",
                    )
                    weights = tf.reshard(
                        weight[0 : 0 + _STRIP, 0:_HEAD, :],
                        (_STRIP @ mesh.strip, _HEAD, _HEAD),
                        "smem",
                    )
                    product = tf.matmul(rows, weights, out_dtype="f32")
                    for head in range(1, _HEADS, 1):
                        head_index = head + 0
                        weight_base = head_index * _HEAD
                        next_rows = tf.reshard(
                            x[head_index : head_index + 1, base : base + _ROW_TILE, :],
                            (1, _ROW_TILE @ mesh.tile, _HEAD),
                            "smem",
                        )
                        next_weights = tf.reshard(
                            weight[
                                0 : 0 + _STRIP,
                                weight_base : weight_base + _HEAD,
                                :,
                            ],
                            (_STRIP @ mesh.strip, _HEAD, _HEAD),
                            "smem",
                        )
                        product = product + tf.matmul(next_rows, next_weights, out_dtype="f32")
                    result = tf.insert_slice(result, tf.cast(product, "bf16"), (0, base, 0))
            return result


@module(entry="project", target=_H200, topologies=(_CTA,))
class _SymbolicStoreOffset:
    """The same program with group_index * 32 as its destination offset."""

    @func
    def project(
        x: Tensor[(_HEADS, _SEQ, _HEAD), "bf16"],
        weight: ConstTensor[(_OUTPUTS, _HIDDEN, _HEAD), "bf16"],
        out: Tensor[(_OUTPUTS, _SEQ, _HEAD), "bf16"],
    ) -> Tensor[(_OUTPUTS, _SEQ, _HEAD), "bf16"]:
        with Mesh(
            ("cta",), layout=(_STRIP, _MESH_TILE), names=("strip", "tile")
        ) as mesh:
            result = out
            for position in tf.tile(_SEQ, _ROW_TILE):
                base = position + 0
                for group in range(_GROUPS):
                    group_index = group + 0
                    store_base = group_index * _STRIP
                    rows = tf.reshard(
                        x[0:1, base : base + _ROW_TILE, :],
                        (1, _ROW_TILE @ mesh.tile, _HEAD),
                        "smem",
                    )
                    weights = tf.reshard(
                        weight[0 : 0 + _STRIP, 0:_HEAD, :],
                        (_STRIP @ mesh.strip, _HEAD, _HEAD),
                        "smem",
                    )
                    product = tf.matmul(rows, weights, out_dtype="f32")
                    for head in range(1, _HEADS, 1):
                        head_index = head + 0
                        weight_base = head_index * _HEAD
                        next_rows = tf.reshard(
                            x[head_index : head_index + 1, base : base + _ROW_TILE, :],
                            (1, _ROW_TILE @ mesh.tile, _HEAD),
                            "smem",
                        )
                        next_weights = tf.reshard(
                            weight[
                                0 : 0 + _STRIP,
                                weight_base : weight_base + _HEAD,
                                :,
                            ],
                            (_STRIP @ mesh.strip, _HEAD, _HEAD),
                            "smem",
                        )
                        product = product + tf.matmul(next_rows, next_weights, out_dtype="f32")
                    result = tf.insert_slice(result, tf.cast(product, "bf16"), (store_base, base, 0))
            return result
