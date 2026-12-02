"""Price ANE task descriptors and the operand boundaries that each task touches."""

from tilefoundry.interfaces import access, cost
from tilefoundry.ir import expr

from .memory import Load
from .ne import Bypass
from .pe import Binary, Pool, Reduce, Unary


@cost.register(Load)
@cost.register(Bypass)
@cost.register(Binary)
@cost.register(Pool)
@cost.register(Reduce)
@cost.register(Unary)
def task_cost(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    """These tasks write one destination; the HIR result aliases that operand."""
    boundaries = access.projected(access.relations_of(call, ctx), call, ctx)
    params = tuple(param for param in expr.signature_of(type(call.target)) if param.kind == "input")[:len(call.args)]
    traffic = []
    for type_, param, boundary in zip(cost.input_types(call, ctx), params, boundaries[:-1], strict=True):
        elements = access.reached_elements(boundary)
        if elements is None:
            ctx.error(call, f"{param.name}: no finite ANE operand traffic")
        size = -(-(elements * type_.dtype.bit_width) // 8)
        traffic.append(cost.TrafficBytes(
            read=size if param.effect & expr.MemoryEffect.READ else 0,
            write=size if param.effect & expr.MemoryEffect.WRITE else 0,
        ))
    return cost.Cost({}, (*traffic, cost.TrafficBytes()), {"ane_td": 1})


__all__ = ["task_cost"]
