# RUN: roundtrip %s:Pair
# RUN: tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn allclose --atol 1e-3 --rtol 4e-3 --out output[1] --fn equal | filecheck %s --check-prefix=DTYPES
# RUN: not tilefoundry check %s:OneOffTwin --inputs random --out output[0] --fn allclose --atol 1e-3 --rtol 4e-3 --out output[1] --fn equal > %t.one-off.txt
# RUN: filecheck %s --input-file %t.one-off.txt --check-prefixes=ONE_OFF,LIMITS
# RUN: not tilefoundry check %s:ZeroTwin --inputs random --out output[0] --fn rel_l2 --max 1e-3 --fn cosine --min 0.999 --out output[1] --fn equal | filecheck %s --check-prefix=ZERO
# RUN: tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn rel_l2 --max 1e-3 --out output[1] --fn equal --json %t.json | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: json_facts %t.json | filecheck %s --check-prefix=JSON --match-full-lines
# RUN: not tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn rel_l2 --max 1e-3 --out output[1] --fn cosine --min 0.99 2>&1 | filecheck %s --check-prefix=AGGREGATE
# RUN: not tilefoundry check %s:ExactTwin --inputs random 2>&1 | filecheck %s --check-prefix=NONE
# RUN: not tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn allclose --atol 1e-3 --out output[1] --fn equal 2>&1 | filecheck %s --check-prefix=BOUND
# RUN: not tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn rel_l2 --max 1e-3 2>&1 | filecheck %s --check-prefix=UNJUDGED
# RUN: tilefoundry check %s:ExactTwin --inputs random --out output[0] --fn rel_l2 --max 1e-3 --out output[1] --fn equal | filecheck %s --check-prefix=PASSING
# RUN: not tilefoundry check %s:OneOffTwin --inputs random --out output[0] --fn allclose --atol 1e-3 --rtol 4e-3 --out output[1] --fn equal --json %t.fail.json | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: json_facts %t.fail.json --key /warnings | filecheck %s --check-prefix=WARNINGS

# DTYPES: output[0]   bf16[1,8]
# DTYPES: allclose(atol=0.001 rtol=0.004)
# DTYPES: output[1]   i64[1,8]
# DTYPES: equal {{.*}}elements 8
# DTYPES: {{^}}PASS
# ONE_OFF: mismatched 1
# ONE_OFF: {{^}}FAIL
# LIMITS: --inputs random makes each activation independently
# LIMITS: Rerun with --inputs files:
# LIMITS: FAIL says the candidate and reference differ
# LIMITS: Establishing accuracy needs an independent high-precision
# LIMITS: reference, which check does not run.
# ZERO-NOT: e+12
# ZERO: ref_norm 0
# ZERO: absolute_l2
# ZERO: the reference norm is zero
# ZERO: one side is entirely zero
# ZERO-NOT: e+12
# QUIET-NOT: {{.+}}
# JSON-NOT: verification
# JSON: $.passed = true
# JSON: $.runs[0].outputs length = 2
# JSON: $.runs[0].outputs[0].fns[0] keys = ["fn", "max", "passed", "rel_l2"]
# JSON: $.runs[0].outputs[0].fns[0].fn = "rel_l2"
# JSON: $.runs[0].outputs[0].fns[0].max = 0.001
# JSON: $.runs[0].outputs[0].fns[0].passed = true
# JSON: $.runs[0].outputs[0].fns[0].rel_l2 = 0.0
# JSON: $.runs[0].outputs[0].path = "output[0]"
# JSON: $.runs[0].outputs[0].ref_norm = {{[1-9][0-9]*(\.[0-9]+)?}}
# JSON: $.runs[0].outputs[1].path = "output[1]"
# JSON-NOT: verification
# AGGREGATE: output[1] is i64; cosine is not meaningful on a discrete output
# NONE: no comparison requested
# BOUND: --fn allclose needs ['--rtol']
# UNJUDGED: no comparison requested for output 'output[1]'
# PASSING-NOT: verification on record
# PASSING-NOT: usable as an oracle
# PASSING-NOT: --inputs random makes each activation independently
# PASSING-NOT: FAIL says the candidate and reference differ
# PASSING-NOT: {{L[123]}}
# PASSING: {{^}}PASS
# PASSING-NOT: verification on record
# PASSING-NOT: usable as an oracle
# PASSING-NOT: {{L[123]}}
# PASSING-NOT: --inputs random makes each activation independently
# PASSING-NOT: FAIL says the candidate and reference differ
# WARNINGS: $[0] = "--inputs random makes each activation independently. A target that relies on semantic relationships between activations can differ at ulp scale without either implementation being wrong. Rerun with --inputs files:... to decide the comparison."
# WARNINGS: $[1] = "FAIL says the candidate and reference differ, not which side is closer to truth. The reference may carry its own rounding; check compares only against it. Establishing accuracy needs an independent high-precision reference, which check does not run."

from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="pair", target=cpu.Target())
class Pair:
    @func
    def pair(x: Tensor[(1, 8), "f32"]):
        return tf.cast(x, dtype="bf16"), tf.cast(x, dtype="i64")


@module(entry="pair", target=cpu.Target())
class ZeroPair:
    @func
    def pair(x: Tensor[(1, 8), "f32"]):
        return tf.cast(x - x, dtype="bf16"), tf.cast(x, dtype="i64")


@runtime.module(Pair)
class ExactTwin:
    @runtime.func
    def pair(self, x):
        return x.bfloat16(), x.long()


@runtime.module(Pair)
class OneOffTwin:
    @runtime.func
    def pair(self, x):
        indices = x.long()
        indices[0, 0] += 1
        return x.bfloat16(), indices


@runtime.module(ZeroPair)
class ZeroTwin:
    @runtime.func
    def pair(self, x):
        return x.bfloat16(), x.long()
