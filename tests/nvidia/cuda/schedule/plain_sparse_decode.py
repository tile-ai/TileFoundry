# RUN: evaluate %s:MaskedSparseDecode %s:Reference --rtol 0.0078125
# RUN: tilefoundry analyze %s:SparseDecode %t.memory.json --memory --compute-cost --json 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# SCHEDULE_CANDIDATES-DAG: $.lines length = 19
# RUN: tilefoundry schedule candidates %s:SparseDecode %t.candidates.json --json 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# RUN: json_facts %t.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE_CANDIDATES-DAG: $.lines[0].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[6].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[7].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[8].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[8].candidates = []
# SCHEDULE_CANDIDATES-DAG: $.lines[16].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[17].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[17].candidates = []

# RUN: json_facts %t.memory.json | filecheck %s --check-prefix=CLIMEM --match-full-lines
# RUN: json_facts %t.memory.json | filecheck %s --check-prefix=CLICOST --match-full-lines
# RUN: json_facts %t.candidates.json | filecheck %s --check-prefix=CLIGATHER --match-full-lines
# CLIQUIET-NOT: {{.+}}
# CLIMEM: $.functions[0].calls[11].memory.operands[0].read = 8192
# CLIMEM: $.functions[0].calls[11].memory.operands[1].arg = 1
# CLIMEM: $.functions[0].calls[11].memory.operands[1].name = "idx"
# CLIMEM: $.functions[0].function_records.memory.footprint.buffers.kv.gmem.total = 8192
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.bool{{.*}}
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.i64{{.*}}
# CLICOST: $.functions[0].function_records["compute-cost"].other_ops.integer.total = {{[1-9][0-9]*}}
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.bool{{.*}}
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.i64{{.*}}
# CLICOST: $.functions[0].function_records["compute-cost"].other_ops.predicate.total = {{[1-9][0-9]*}}
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.bool{{.*}}
# CLICOST-NOT: $.functions[0].function_records["compute-cost"].flops.i64{{.*}}
# CLIGATHER: $.lines[5].candidates = []
# CLIGATHER: $.lines[5].op = "tf.index_select"
# CLIGATHER: $.lines[5].refused length = 1
# CLIGATHER: $.lines[5].refused[0].id = "T.copy_async"
# CLIGATHER: $.lines[5].refused[0].reason = "mesh:{{.*}}Topology(\"cta\"{{.*}}

# RUN: roundtrip %s:SparseDecode

"""A reduced sparse decode: gather, masked softmax(Q K^T), then P V.

The query is a strided four-dimensional window, indices use i64 arithmetic,
and a nested row loop carries two shared tiles. No instruction is selected.
"""

from tests.nvidia.cuda.schedule.Inputs.sparse_decode_reference import Inputs
from tests.nvidia.cuda.schedule.Inputs.sparse_decode_reference import Reference as Reference
from tilefoundry import func, module
from tilefoundry.dsl import Mesh, ReduceKind, Tensor, Topology, tf
from tilefoundry.ir import types
from tilefoundry_nvidia import cuda

NEG_INF = float("-inf")


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256)),
)
class SparseDecode:
    @func
    def gemm(
        q: Tensor[(1, 2, 128, 64), "bf16"],
        kv: Tensor[(1, 256, 1, 64), "bf16"],
        idx: Tensor[(64,), "i64"],
    ) -> Tensor[(64, 64), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
            t = 1
            h0 = 32
            query = tf.reshape(q[0:1, t : t + 1, h0 : h0 + 64, :], (64, 64))
            table = tf.reshape(kv, (256, 64))
            rows = tf.index_select(table, idx, fill_value=0)
            qs = tf.zeros(Tensor[(64, 64), "bf16", types.Layout((64, 64), (64, 1)), "smem"])
            ks = tf.zeros(Tensor[(64, 64), "bf16", types.Layout((64, 64), (64, 1)), "smem"])
            with cta[:] as _rows:
                for r in range(64):
                    qr = tf.reshard(query[r : r + 1, :], (1, 64), "smem")
                    kr = tf.reshard(rows[r : r + 1, :], (1, 64), "smem")
                    with cta[:] as _row:
                        qs = tf.insert_slice(qs, qr, (r, 0))
                        ks = tf.insert_slice(ks, kr, (r, 0))
            kt = tf.bitcast(ks, types.Layout((64, 64), (1, 64)))
            s = tf.matmul(qs, kt, out_dtype="f32")
            ii = tf.reshard(idx, (64,), "rmem") + 0
            live = tf.binary(ii >= 0, ii < 256, kind="and")
            live = tf.reshape(live, (1, 64))
            s = tf.where(live, s, NEG_INF)
            peak = tf.reduce(s, axes=(1,), keepdim=True, kind=ReduceKind.MAX)
            p = tf.exp(s - peak)
            denom = tf.reduce(p, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
            p = tf.cast(p / denom, "bf16")
            v = tf.reshard(ks, types.Layout(((8, 8), (8, 8)), ((64, 512), (1, 8))), "smem")
            result = tf.cast(tf.matmul(p, v, out_dtype="f32"), "bf16")
        return result


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class MaskedSparseDecode:
    inputs = Inputs
    decode = SparseDecode

    @func
    def run(q: Tensor[(1, 2, 128, 64), "bf16"], kv: Tensor[(1, 256, 1, 64), "bf16"]):
        query, keys, idx = inputs(q, kv)
        return decode(query, keys, idx)
