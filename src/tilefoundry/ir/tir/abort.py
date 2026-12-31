"""TIR abort effect operation."""

from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import expr, pattern, types


@expr.register_op(dialect="T", category="control")
class Abort(expr.Op):
    execution_mesh = pattern.thread_execution_mesh()
    message = expr.ParamDef(kind="attribute", annotation=str, default="")


@typeinfer.register(Abort)
def _(call, ctx) -> types.TupleType:
    return types.TupleType.Void


access.register_relation(Abort)(access.identity_relations)


__all__ = ["Abort"]
