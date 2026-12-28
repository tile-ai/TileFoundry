# RUN: tilefoundry schedule candidates %s %t.bound.json --json --dim=chunks=32 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# SCHEDULE_CANDIDATES-DAG: $.lines length = 15
# RUN: tilefoundry schedule candidates %s:ChunkRmsNorm %t.schedule.candidates.json --json --dim chunks=16
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[1].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[3].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[7].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[8].op = "tf.mul"
# SCHEDULE_CANDIDATES-DAG: $.lines[8].candidates[0].id = "T.binary"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].op = "tf.add"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].candidates[0].id = "T.binary"
# SCHEDULE_CANDIDATES-DAG: $.lines[10].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[11].op = "tf.sub"
# SCHEDULE_CANDIDATES-DAG: $.lines[11].candidates[0].id = "T.binary"
# SCHEDULE_CANDIDATES-DAG: $.lines[12].op = "tf.mul"
# SCHEDULE_CANDIDATES-DAG: $.lines[12].candidates[0].id = "T.binary"
# SCHEDULE_CANDIDATES-DAG: $.lines[13].op = "tf.mul"
# SCHEDULE_CANDIDATES-DAG: $.lines[13].candidates[0].id = "T.binary"
# SCHEDULE_CANDIDATES-DAG: $.lines[14].op = "tf.reshard"

# RUN: json_facts %t.bound.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# RUN: json_facts %t.bound.json --key /source | filecheck %s --check-prefix=CLISOURCE --match-full-lines -DSOURCE=%s
# RUN: not tilefoundry schedule candidates %s %t.invalid --dim=chunks=33 2>&1 | filecheck %s --check-prefix=INVALID
# RUN: not diff %t.invalid %t.invalid
# RUN: not tilefoundry schedule candidates %s %t.unbound 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: not diff %t.unbound %t.unbound
# CLIQUIET-NOT: {{.+}}
# CLISOURCE: [[SOURCE]]
# INVALID: [1, 32]
# UNBOUND: chunks is declared as [1, 32]
# UNBOUND: bind it with --dim

# RUN: roundtrip %s:ChunkRmsNorm

"""Chunk-parallel gated RMS normalization over a symbolic sequence length.

The (head, chunk) mesh gives the head axis a symbolic stride (#201).
Scheduled scalar and lhs size-one broadcasts share a program with automatic
rank-one and scalar broadcasts (#200). This remains a plain scheduling fixture:
only two binaries select instructions; the other sites still need candidates.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

H = 4
BT = 64
D = 128
EPS = 1e-6
NC = DimVar("chunks", 1, 32)
T_LEN = NC * BT


@module(
    entry="chunk_rmsnorm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 132), Topology("thread", 128)),
)
class ChunkRmsNorm:
    @func
    def chunk_rmsnorm(
        x: Tensor[(H, T_LEN, D), "f32"],
        gate: Tensor[(H, T_LEN, D), "f32"],
        gamma: Tensor[(D,), "f32"],
        beta: Tensor[(D,), "f32"],
    ) -> Tensor[(H, T_LEN, D), "f32"]:
        with Mesh(("cta",), layout=(H, NC), names=("head", "chunk")) as cta:
            tile = tf.reshard(x, (H @ cta.head, T_LEN @ cta.chunk, D), "smem")
            gates = tf.reshard(gate, (H @ cta.head, T_LEN @ cta.chunk, D), "smem")
            with Mesh(("thread",), layout=(BT,), names=("row",)) as lanes:
                row = tf.reshard(tile, (H @ cta.head, T_LEN @ (cta.chunk, lanes.row), D), "rmem")
                gate_row = tf.reshard(
                    gates, (H @ cta.head, T_LEN @ (cta.chunk, lanes.row), D), "rmem"
                )
                scale = tf.reshard(gamma, (D,), "rmem")
                bias = tf.reshard(beta, (D,), "rmem")
                mean = tf.reduce(tf.square(row), axes=(-1,), keepdim=True, kind=ReduceKind.MEAN)
                shifted_dst = tf.empty(
                    Tensor[
                        (H, T_LEN, 1), "f32",
                        (H @ cta.head, T_LEN @ (cta.chunk, lanes.row), 1),
                        "rmem",
                    ],
                )
                shifted = tf.schedule((mean, EPS, shifted_dst), op=T.binary(kind=BinaryKind.ADD))
                inv = tf.rsqrt(shifted)
                normed_dst = tf.empty(
                    Tensor[
                        (H, T_LEN, D), "f32",
                        (H @ cta.head, T_LEN @ (cta.chunk, lanes.row), D),
                        "rmem",
                    ],
                )
                normed = tf.schedule((inv, row, normed_dst), op=T.binary(kind=BinaryKind.MUL))
                scaled = normed * scale
                affine = bias + scaled
                mixed = affine * (1.0 - gate_row)
                out = mixed * 0.5
            return tf.reshard(out, (H, T_LEN, D), "gmem")
