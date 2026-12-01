"""Pin the memory and time model for codebook weights on the ANE."""

from pathlib import Path

import torch

from tests.core._corpus import reload
from tilefoundry import analysis, cli, inspection
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir.schedule import ScheduleOp
from tilefoundry_apple.ane.ir.tir import Conv, Load, Store

FIXTURE = Path(__file__).parents[1] / "fixtures" / "scheduled" / "conv_palette_cost.py"


def test_palette_weights_use_index_bytes_and_fp16_math():
    module = cli.load_authored_ir(str(FIXTURE))
    entry = module.entry_function()
    plain = reload(inspection.as_script(module).replace("f16p4", "f16").replace("f16p6", "f16")
                   .replace("f16p8", "f16"), module.name)
    x = torch.arange(256, dtype=torch.float16).reshape(1, 16, 1, 16) / 256
    weights = torch.eye(16, dtype=torch.float16).reshape(16, 16, 1, 1)
    assert torch.equal(evaluator.evaluate(module, x, weights, weights, weights),
                       evaluator.evaluate(plain, x, weights, weights, weights))

    result = analysis.analyze(
        *analysis.check_program(module, entry, topology="engine"),
        analysis=("memory", "compute-cost", "performance"), topology="engine",
    )
    region = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
    assert {life.value.expr.name: life.bytes for life in region.lifetimes
            if life.persistent and isinstance(life.value.expr, expr.Var) and life.value.expr.is_const} == {
        "w4": 128, "w6": 192, "w8": 256,
    }
    seen = {}
    for node in core.collect_exprs(result.function.body):
        if not isinstance(node, expr.Call) or not isinstance(node.target, ScheduleOp):
            continue
        op = node.target.op
        work = expr.get_metadata(node, analysis.ComputeCostMetadata)
        moved = expr.get_metadata(node, analysis.MemoryMetadata)
        if isinstance(op, Conv):
            seen[node.args[1].type.dtype.bit_width] = moved.operands[1].read
            assert work.flops.of("f16").total == 8192
        if isinstance(op, (Load, Conv)):
            assert work.other_ops.of("ane_td").total == 1
            timeline = expr.get_metadata(node, analysis.PerformanceMetadata).timeline
            assert timeline.end_ns - timeline.start_ns == (3301 if isinstance(op, Load) else 3302)
        if isinstance(op, Store):
            assert work.other_ops.of("ane_td") is None
            assert moved.traffic.storage.of("gmem").total.write == 512
    assert seen == {4: 128, 6: 192, 8: 256}
