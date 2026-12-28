"""Lowering cases whose intermediate symbolic layouts require direct construction."""

from dataclasses import replace
from pathlib import Path

import pytest

from tests.common import _lower_for_build
from tilefoundry import analysis, cli, services
from tilefoundry.interfaces import schedule
from tilefoundry.ir import core, dim, expr, hir, types
from tilefoundry.ir.hir import tensor
from tilefoundry.passes import transforms
from tilefoundry_nvidia.cuda.ir.tir import nn
from tilefoundry_nvidia.cuda.passes import transforms as passes_transforms

_UNIT = expr.Var("unit", type=types.TensorType.from_scalar(expr.DType.i64))


@pytest.mark.parametrize(
    ("placed_at", "column", "offset"),
    [
        pytest.param(
            services.simplify_dim("mul", (4096, _UNIT)), 16,
            services.simplify_dim("add", (services.simplify_dim("mul", (4096, _UNIT)), 16)),
            id="period-multiple",
        ),
        pytest.param(
            services.simplify_dim("sub", (_UNIT, 16)),
            16,
            _UNIT,
            id="moved-back-to-the-coordinate",
        ),
    ],
)
def test_swizzled_window_over_a_mesh_coordinate_stores_its_full_offset_normalized(
    placed_at, column, offset
):
    swizzled = types.ComposedLayout(types.Swizzle(3, 3, 3), placed_at, types.Layout((64, 64), (64, 1)))
    written = types.TensorType((64, 64), expr.DType.f16, swizzled, expr.StorageKind.SMEM)
    ring = expr.Var("ring", type=written)
    desired = replace(written, shape=(64, 16), layout=types.Layout((64, 16), (64, 1)))
    function = core.Function.from_parts(name="window", params=(ring,), body=ring, return_type=written)
    (held,) = function.params
    assert held.type.layout.offset == services.normalize_dim(placed_at)
    starts = (dim.i64_const(0), dim.i64_const(column))
    _, placed = transforms.StoragePlan(function).window(held, desired, starts)
    assert placed.layout.offset == services.normalize_dim(offset)
    for stored in (held.type.layout.offset, placed.layout.offset):
        assert all(leaf is _UNIT for leaf in _runtime_leaves(stored))


def _runtime_leaves(value) -> list[expr.Var]:
    if isinstance(value, expr.Var):
        return [value]
    if isinstance(value, expr.Call):
        return [leaf for arg in value.args for leaf in _runtime_leaves(arg)]
    return []


@pytest.mark.parametrize("failure", ("leftmost", "runtime"))
def test_projection_names_bad_repeat_mode(failure):
    """A refused repeat names its mode, also beside a mode a stored runtime extent sizes."""
    source = Path(__file__).parents[1] / "schedule/hir_wgmma_n16_within_warpgroup_share.py"
    module = cli.load_authored_ir(str(source))
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory",))
    sched = next(
        value
        for value in core.collect_exprs(result.function.body)
        if isinstance(value, expr.Call)
        and isinstance(value.target, hir.schedule.ScheduleOp)
        and isinstance(value.target.op, nn.TiledMma)
    )
    acc, lhs, rhs = (arg.type for arg in sched.args)
    if failure == "leftmost":
        layout = replace(
            acc.layout, layout=types.Layout((4, 2, 8, 2, 2, 4, 6), (16, 8, 1, 3072, 1024, 128, 64))
        )
        operands = (replace(acc, layout=layout), lhs, rhs)
        reason = "acc axis 1: repeat is not leftmost at mode 4"
    else:
        rows = expr.Var("rows", type=types.TensorType.from_scalar(expr.DType.i64))
        rows.attach_metadata(expr.RangeMetadata(2, 3))
        extent = services.simplify_dim("mul", (1, rows))
        modes = types.Layout((4, extent, 8, 2, 2, 4, 6), (16, 8, 1, 3072, 1024, 128, 64))
        layout = replace(acc.layout, layout=modes)
        shape = (services.simplify_dim("mul", (32, extent)), acc.shape[1])
        stored = dim.canonicalize_dims(replace(acc, shape=shape, layout=layout))
        assert stored.layout.layout.shape[1] is rows
        operands = (stored, lhs, rhs)
        reason = "acc axis 0: repeat is not leftmost at mode 0"
    with pytest.raises(schedule.RefusalError, match=reason):
        schedule.project(sched.target.op, operands, None)


def _m1_analysis():
    source = Path(__file__).parents[1] / "schedule/wgmma_a_k_major.py"
    module = cli.load_authored_ir(str(source))
    return (
        source,
        module,
        analysis.analyze(
            *analysis.check_program(module, module.entry_function()),
            analysis=("memory", "sync"),
        ),
    )


def _assert_cli_lowering_error(
    source: Path,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "failed.py"
    assert cli.main(["schedule", "finalize", str(source), str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err
    assert not out.exists()


def test_lowering_rejects_offsetless_result(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, _module, result = _m1_analysis()
    addressable = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call)
        and isinstance(node.target, tensor.Empty)
        and node.type.storage is expr.StorageKind.SMEM
    )
    addressable.detach_metadata(analysis.MemoryMetadata)
    monkeypatch.setattr(analysis, "analyze", lambda *_args, **_kwargs: result)

    _assert_cli_lowering_error(source, "addressable smem result but no offsets", tmp_path, capsys)


def test_tensor_map_lowering_refuses_nonunit_leading_stride(monkeypatch):
    operand = passes_transforms.CudaLowering.tensor_map_operand

    def strided(visitor, global_, global_type, shared_type, ctx):
        layout = global_type.layout
        global_type = replace(global_type, layout=types.Layout(layout.shape, tuple(2 * stride for stride in layout.strides)))
        return operand(visitor, global_, global_type, shared_type, ctx)

    monkeypatch.setattr(passes_transforms.CudaLowering, "tensor_map_operand", strided)
    source = Path(__file__).parents[1] / "schedule/hir_grouped_persistent_store.py"
    with pytest.raises(transforms.LoweringError, match="TMA leading global stride must be 1, got 2"):
        _lower_for_build(cli.load_authored_ir(f"{source}:GroupedPersistentStore"))
