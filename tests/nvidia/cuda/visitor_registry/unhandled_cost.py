# RUN: roundtrip %s:Extension
# RUN: not tilefoundry analyze %s --compute-cost 2>&1 | filecheck %s
# CHECK: {{^}}tilefoundry: error: no cost evaluator registered for NoCost

from tilefoundry.dsl import *
from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import expr
from tilefoundry_nvidia import cuda


@expr.register_op(dialect="tf", category="tests", name="no_cost")
class NoCost(expr.Op):
    """An extension that provides type inference and access, with cost omitted."""

    x = expr.ParamDef(kind="input", pattern=pattern.Tensor())


@typeinfer.register(NoCost)
def infer(call, ctx):
    return ctx.type_of(call.args[0])


access.register_relation(NoCost)(access.identity_relations)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class Extension:
    @func
    def run(x: Tensor[(32,), "f32"]):
        return tf.no_cost(x)
