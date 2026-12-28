from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rt", target=cpu.Target())
class CastF4e2m1:
    @func
    def rt(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f4e2m1"]:
        return tf.cast(x, "f4e2m1")

# RUN: roundtrip %s:CastF4e2m1
# RUN: not evaluate %s:CastF4e2m1 %s:Reference 2>&1 | filecheck %s

# CHECK: {{^}}EvalError: {{.*}}unsupported dtype{{.*}}f4e2m1


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x
