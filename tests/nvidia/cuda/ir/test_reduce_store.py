"""Partial stores charge only the hardware transfer in a projected cost context."""

from tilefoundry.interfaces import cost
from tilefoundry.ir import expr, hir, types
from tilefoundry_nvidia.cuda.ir.tir import memory


def _types():
    cta = types.Mesh((types.Topology("cta", 2),), types.Layout((2,), (1,)))
    src = types.TensorType(
        (64, 64),
        expr.DType.f32,
        types.ShardLayout(types.Layout((64, 64), (64, 1)), (types.Partial("sum"),), cta),
        expr.StorageKind.SMEM,
    )
    dst = types.TensorType((64, 64), expr.DType.f32, types.Layout((64, 64), (64, 1)), expr.StorageKind.GMEM)
    return src, dst


def test_reduce_store_cost_via_schedule():
    src, dst = _types()
    args = (expr.Var("src", type=src), expr.Var("dst", type=dst))
    call = expr.Call(hir.schedule.ScheduleOp(op=memory.CopyReduceAsyncTensor()), args, type=dst)
    cost_value = cost.Visitor().visit(
        call, cost.Context(topology="cta", topologies=(types.Topology("cta", 2),))
    )
    assert not cost_value.flops and not cost_value.service
    assert cost_value.traffic == (cost.TrafficBytes(read=16_384), cost.TrafficBytes(write=16_384), cost.TrafficBytes())
