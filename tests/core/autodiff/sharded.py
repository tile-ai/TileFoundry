# RUN: not differentiate %s:Layer --wrt q 2>&1 | filecheck %s --check-prefixes=APIDIAG0,APIDIAG0_API
# RUN: not tilefoundry autodiff %s:Layer --wrt q 2>&1 | filecheck %s --check-prefixes=APIDIAG0,APIDIAG0_CLI
# RUN: not differentiate %s:Layer --wrt x --recompute Layer.forward:nope 2>&1 | filecheck %s --check-prefixes=APIDIAG1,APIDIAG1_API
# RUN: not tilefoundry autodiff %s:Layer --wrt x --recompute Layer.forward:nope 2>&1 | filecheck %s --check-prefixes=APIDIAG1,APIDIAG1_CLI
# RUN: tilefoundry autodiff %s:Layer --wrt x,w --saved > %t.SAVED.table
# RUN: filecheck %s --input-file %t.SAVED.table --check-prefix=SAVED_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.SAVED.table --check-prefix=SAVED_RULES --match-full-lines
# RUN: tilefoundry autodiff %s:Layer --wrt x,w --recompute Layer.forward:full --saved > %t.RECOMPUTED.table
# RUN: filecheck %s --input-file %t.RECOMPUTED.table --check-prefix=RECOMPUTED_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.RECOMPUTED.table --check-prefix=RECOMPUTED_RULES --match-full-lines

# APIDIAG0-NOT: {{.+}}
# APIDIAG0_API: ValueError:
# APIDIAG0_CLI: tilefoundry: error:
# APIDIAG0-SAME: differentiate: wrt 'q' is not a parameter of Layer.forward (x, w)
# APIDIAG0-NOT: {{.+}}

# APIDIAG1-NOT: {{.+}}
# APIDIAG1_API: ValueError:
# APIDIAG1_CLI: tilefoundry: error:
# APIDIAG1-SAME: recompute 'Layer.forward:nope': 'forward' binds no value named 'nope'
# APIDIAG1-NOT: {{.+}}

# SAVED_VALUES-NOT: {{.+}}
# SAVED_VALUES: saved shape bytes layout buffer from
# SAVED_VALUES-DAG: h (8, 6) 96 Split(0) {{\S+}} {{.*}}
# SAVED_VALUES-DAG: full (6, 4) 96 - {{\S+}} {{.*}}
# SAVED_VALUES-DAG: x {{\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+}}parameter
# SAVED_VALUES: held 192
# SAVED_VALUES-NEXT: parameters 64
# SAVED_VALUES-NOT: {{.+}}

# SAVED_RULES-NOT: {{^(?!(?:full|h|x)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+[^\n]+$}}

# RECOMPUTED_VALUES-NOT: {{.+}}
# RECOMPUTED_VALUES: saved shape bytes layout buffer from
# RECOMPUTED_VALUES-DAG: w {{\([^\n)]*\)}} 48 Split(0) {{\S+}} {{.*}}
# RECOMPUTED_VALUES-DAG: {{h[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+[^\n]+}}
# RECOMPUTED_VALUES-DAG: {{x[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+[^\n]+}}
# RECOMPUTED_VALUES: held {{[0-9]+}}
# RECOMPUTED_VALUES-NEXT: parameters {{[0-9]+}}
# RECOMPUTED_VALUES-NOT: {{.+}}

# RECOMPUTED_RULES-NOT: {{^(?!(?:h|w|x)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+[^\n]+$}}
# RUN: gradients %s:Layer --wrt x,w --details | filecheck %s --check-prefix=CASE55 --match-full-lines
# RUN: tilefoundry autodiff %s:Layer %t.case55.py --wrt x,w
# RUN: roundtrip %t.case55.py:LayerForward
# RUN: roundtrip %t.case55.py:LayerBackward
# RUN: as_script %t.case55.py:LayerForward %t.case55.py:LayerBackward > %t.printed
# RUN: diff %t.case55.py %t.printed
# RUN: not differentiate %s --wrt w --recompute Nope.forward:full 2>&1 | filecheck %s --check-prefix=REFUSED12
# RUN: not differentiate %s --wrt w --recompute Layer.nope:full 2>&1 | filecheck %s --check-prefix=REFUSED13
# RUN: not differentiate %s --wrt w --recompute Layer.forward:nope 2>&1 | filecheck %s --check-prefix=REFUSED14
# RUN: not differentiate %s --wrt w --recompute Layer.forward:w 2>&1 | filecheck %s --check-prefix=REFUSED15

# CASE55: reshards[{{[0-9]+}}] = "(Partial(reduction='sum'),) -> (Split(axis=0),)"
# CASE55: saved keys = ["full", "h", "x"]
# CASE55: saved.full.buffer = null
# CASE55: saved.full.origin = "reshard  sharded.py:[[# @LINE + 30]]"
# CASE55: saved.full.shape length = 2
# CASE55: saved.full.shape[0] = 6
# CASE55: saved.full.shape[1] = 4
# CASE55: saved.x.origin = "parameter"

# REFUSED12: {{^}}ValueError: {{.*}}no Module named 'Nope'

# REFUSED13: {{^}}ValueError: {{.*}}symbol 'nope' must resolve to exactly one function

# REFUSED14: {{^}}ValueError: {{.*}}binds no value named 'nope'

# REFUSED15: {{^}}ValueError: {{.*}}'w' is a parameter
"""FSDP on two GPUs: the weight is split, gathered, and its gradient reduce-scattered."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M, K, N = 8, 4, 6


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class Layer:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(x: Tensor[(M @ mesh.shard, K), "f32", "gmem"], w: Tensor[(N @ mesh.shard, K), "f32", "gmem"]):
        with mesh:
            full = tf.reshard(w, layout=(N, K), storage="gmem")
            h = tf.matmul(x, full, b_layout="NK")
            return h * h
