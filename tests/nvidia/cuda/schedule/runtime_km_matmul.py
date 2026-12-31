# RUN: roundtrip %s:RuntimeRows
# RUN: tilefoundry schedule candidates %s:RuntimeRows %t.runtime.json --json 2>&1 | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: json_facts %t.runtime.json --key /lines | filecheck %s --check-prefix=ROWS --match-full-lines
# RUN: tilefoundry schedule candidates %s:LiteralRows %t.literal.json --json 2>&1 | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: json_facts %t.literal.json --key /lines | filecheck %s --check-prefix=ROWS --match-full-lines
# RUN: json_facts %t.runtime.json --key /lines/0/op > %t.runtime.op
# RUN: json_facts %t.literal.json --key /lines/0/op > %t.literal.op
# RUN: diff %t.runtime.op %t.literal.op
# RUN: json_facts %t.runtime.json --key /lines/0/candidates > %t.runtime.candidates
# RUN: json_facts %t.literal.json --key /lines/0/candidates > %t.literal.candidates
# RUN: diff %t.runtime.candidates %t.literal.candidates
# RUN: json_facts %t.runtime.json --key /lines/0/refused > %t.runtime.refused
# RUN: json_facts %t.literal.json --key /lines/0/refused > %t.literal.refused
# RUN: diff %t.runtime.refused %t.literal.refused

# QUIET-NOT: {{.+}}
# ROWS: $ length = 1

"""A K-major matmul reducing over ``n`` rows read at run time, and its twin over eight."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_UNITS = (Topology("cta", 1), Topology("thread", 1))


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=_UNITS)
class RuntimeRows:
    @func
    def f(x: Tensor[(64, 64), "f16", "gmem"], y: Tensor[(64, 64), "f16", "gmem"], n: Tensor[(), "i64"]):
        return tf.matmul(x[0:n, :], y[0:n, :], a_layout="KM")


@module(entry="f", target=cuda.Target("nvidia.h200_sxm"), topologies=_UNITS)
class LiteralRows:
    @func
    def f(x: Tensor[(64, 64), "f16", "gmem"], y: Tensor[(64, 64), "f16", "gmem"], n: Tensor[(), "i64"]):
        return tf.matmul(x[0:8, :], y[0:8, :], a_layout="KM")
