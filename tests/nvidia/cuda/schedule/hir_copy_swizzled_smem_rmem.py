# RUN: analyze %s:CopySwizzledSmemRmem --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:CopySwizzledSmemRmem --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:CopySwizzledSmemRmem %s:Reference --reload

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.rmem_peaks keys = ["thread@0:32#0", "thread@0:32#1", "thread@0:32#2", "thread@0:32#3"]
# SCHEDULE: details.rmem_peaks["thread@0:32#0"] = 2048
# SCHEDULE: details.rmem_peaks["thread@0:32#1"] = 1024
# SCHEDULE: details.rmem_peaks["thread@0:32#2"] = 2048
# SCHEDULE: details.rmem_peaks["thread@0:32#3"] = 2048
# SCHEDULE: details.smem_peak = 2048

# LAUNCH: launch(copy,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=2056{{[,)]}}

"""Scheduled swizzled SMEM <-> sharded RMEM copies, verified against TMA."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

ROWS = 16
COLS = 64
SLICE_ROWS = 8


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class CopySwizzledSmemRmem:
    """Exercises both ``local_as`` directions and a nonzero-offset swizzled slice.

    TMA loads ``x`` into SW128 SMEM; threads copy both the full ``(16, 64)``
    tile (2 rows x 16 cols per thread, active on both swizzle bands) and the
    row-1 slice ``[1:9, :]`` (offset 64, overlapping the active row swizzle
    band) into sharded RMEM, and store ``x`` back through a second SW128 SMEM
    tile and TMA store so neither direction can cancel the other.
    """

    @func
    def copy(
        x: Tensor[(ROWS, COLS), "bf16"],
    ) -> Tensor[(ROWS * 2 + SLICE_ROWS, COLS), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as warp:
                out = tf.empty(Tensor[(ROWS * 2 + SLICE_ROWS, COLS), "bf16"])

                smem_in_dst = tf.empty(
                    Tensor[
                        (ROWS, COLS),
                        "bf16",
                        ((ROWS, COLS), (COLS, 1)) | Swizzle(3, 3, 3),
                        "smem",
                    ]
                )
                smem_in = tf.schedule((x, smem_in_dst), op=T.copy_async_tensor())

                with Mesh(warp, layout=((8, 4), (4, 1)), names=("row", "col")) as m:
                    rmem_in_dst = tf.empty(
                        Tensor[
                            (ROWS, COLS),
                            "bf16",
                            ((8 @ m.row, 2, 4 @ m.col, 16), (128, 64, 16, 1)),
                            "rmem",
                        ]
                    )
                    rmem_in = tf.schedule((smem_in, rmem_in_dst), op=T.copy())
                    top_dst = tf.empty(Tensor[(ROWS, COLS), "bf16"])
                    top = tf.schedule((rmem_in, top_dst), op=T.copy())
                    out = tf.insert_slice(out, top, (0, 0))

                with Mesh(warp, layout=((4, 8), (8, 1)), names=("srow", "scol")) as ms:
                    slice_dst = tf.empty(
                        Tensor[
                            (SLICE_ROWS, COLS),
                            "bf16",
                            ((4 @ ms.srow, 2, 8 @ ms.scol, 8), (128, 64, 8, 1)),
                            "rmem",
                        ]
                    )
                    slice_rmem = tf.schedule(
                        (smem_in[1 : 1 + SLICE_ROWS, :], slice_dst), op=T.copy()
                    )
                    mid_dst = tf.empty(Tensor[(SLICE_ROWS, COLS), "bf16"])
                    mid = tf.schedule((slice_rmem, mid_dst), op=T.copy())
                    out = tf.insert_slice(out, mid, (ROWS, 0))

                with Mesh(warp, layout=((8, 4), (4, 1)), names=("row", "col")) as m:
                    rmem_out_dst = tf.empty(
                        Tensor[
                            (ROWS, COLS),
                            "bf16",
                            ((8 @ m.row, 2, 4 @ m.col, 16), (128, 64, 16, 1)),
                            "rmem",
                        ]
                    )
                    rmem_out = tf.schedule((x, rmem_out_dst), op=T.copy())
                    smem_out_dst = tf.empty(
                        Tensor[
                            (ROWS, COLS),
                            "bf16",
                            ((ROWS, COLS), (COLS, 1)) | Swizzle(3, 3, 3),
                            "smem",
                        ]
                    )
                    smem_out = tf.schedule((rmem_out, smem_out_dst), op=T.copy())

                bot_dst = tf.empty(Tensor[(ROWS, COLS), "bf16"])
                bot = tf.schedule((smem_out, bot_dst), op=T.copy_async_tensor())
                out = tf.insert_slice(out, bot, (ROWS + SLICE_ROWS, 0))
                return out


@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(x: Tensor[(ROWS, COLS), "bf16"]):
        return tf.concat((x, x[1 : 1 + SLICE_ROWS, :], x), axis=0)
