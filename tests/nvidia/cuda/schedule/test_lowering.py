"""Scheduling lowering checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import isl
import pytest

from tests.common import _lower_for_build
from tests.nvidia.cuda.schedule._support import (
    _RetainedStatements,
    _UnstatedInstruction,
)
from tilefoundry import analysis, cli, services
from tilefoundry.interfaces import access, schedule, typeinfer
from tilefoundry.ir import core, dim, expr, hir, types
from tilefoundry.ir.hir import tensor
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize
from tilefoundry_nvidia.cuda.ir.tir import nn
from tilefoundry_nvidia.cuda.passes import transforms as passes_transforms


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


def test_lowering_rejects_missing_access_relation(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, _module, result = _m1_analysis()
    transfer = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call)
        and isinstance(node.target, hir.schedule.ScheduleOp)
        and not isinstance(node.target.op, nn.TiledMma)
    )
    monkeypatch.delitem(access.relation_registry.entries, type(transfer.target.op))
    monkeypatch.setattr(analysis, "analyze", lambda *_args, **_kwargs: result)

    _assert_cli_lowering_error(source, "states no access relations", tmp_path, capsys)


def test_finalize_rejects_missing_memory_analysis():
    module = cli.load_authored_ir(str(Path(__file__).parents[3] / 'nvidia/cuda/schedule/hir_smem_padded_stages.py'))
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()), analysis=("compute-cost",)
    )
    with pytest.raises(transforms.LoweringError, match="finalize needs the result of analyze"):
        finalize(result)


@pytest.mark.parametrize("coordinate_division", [False, True])
def test_view_strides_distinguish_divisions(coordinate_division):
    source = expr.Var("x", type=types.TensorType((64,), expr.DType.f32, types.Layout((64,), (1,)), expr.StorageKind.GMEM))
    desired = replace(source.type, shape=(8,), layout=types.Layout((8,), (1,)))
    relation = access.Relation(isl.map("{ [i] -> [floor(i/2)] : 0 <= i < 8 }"))
    if not coordinate_division:
        tile = expr.Var("tile", type=types.TensorType.from_umat_scalar(expr.DType.i64))
        relation = access.Relation(
            isl.map("[tile] -> { [i] -> [i + floor(tile/4)] : 0 <= i < 8 }"), {"tile": tile}
        )
    function = core.Function.from_parts(name="view", params=(source,), body=source, return_type=source.type)
    storage = transforms.StoragePlan(function)
    values = {} if coordinate_division else {id(tile): tile}
    if coordinate_division:
        with pytest.raises(transforms.LoweringError, match="non-affine address"):
            storage.view(source, relation, desired, values=values)
    else:
        view = storage.view(source, relation, desired, values=values)
        assert view.type.layout == types.Layout((8,), (1,))


_UNIT =expr.Var("unit", type=types.TensorType.from_scalar(expr.DType.i64))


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


def test_lowering_rejects_unknown_hir_call(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, _module, result = _m1_analysis()
    view = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call) and type(node.target).__name__ == "Slice"
    )
    view.target = _UnstatedInstruction()
    monkeypatch.setattr(analysis, "analyze", lambda *_args, **_kwargs: result)

    _assert_cli_lowering_error(
        source, "_UnstatedInstruction states no access relations", tmp_path, capsys
    )


def test_lowering_rejects_unscheduled_gmem_cast(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, _module, result = _m1_analysis()
    cast = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call) and isinstance(node.target, tensor.Cast)
    )
    cast.type = replace(cast.type, storage=expr.StorageKind.GMEM)
    monkeypatch.setattr(analysis, "analyze", lambda *_args, **_kwargs: result)

    _assert_cli_lowering_error(
        source,
        "addressable gmem result but no offsets",
        tmp_path,
        capsys,
    )


def test_projection_rejects_partial_atom_tiles() -> None:
    source = Path(__file__).parents[1] / "schedule/hir_wgmma_repeat_along_k.py"
    module = cli.load_authored_ir(str(source))
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory",))
    sched = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call)
        and isinstance(node.target, hir.schedule.ScheduleOp)
        and isinstance(node.target.op, nn.TiledMma)
    )
    acc, lhs, rhs = (arg.type for arg in sched.args)
    with pytest.raises(
        schedule.RefusalError, match="iteration extent 17 is not divisible by single-issue extent 16"
    ):
        schedule.project(
            sched.target.op,
            (replace(acc, shape=(acc.shape[0], 17)), lhs, replace(rhs, shape=(rhs.shape[0], 17))),
            None,
        )


@pytest.mark.parametrize("failure", ("leftmost", "runtime", "factor"))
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
    elif failure == "runtime":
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
    else:
        layout = replace(
            rhs.layout,
            outer=types.Layout(((3, 4, 16), (3, 2, 2, 8)), ((6144, 16, 1), (8192, 1024, 512, 64))),
        )
        operands = (acc, lhs, replace(rhs, layout=layout))
        reason = "rhs iteration axis 1: repeat mode .* cannot factor as"
    with pytest.raises(schedule.RefusalError, match=reason):
        schedule.project(sched.target.op, operands, None)


@pytest.mark.parametrize(
    ("name", "issues"), (("wgmma_repeat_along_n_order", 4), ("wgmma_k_slices_of_wide_run", 2))
)
def test_lowering_issues_statically_without_readmission(name, issues, monkeypatch):
    source = Path(__file__).parents[1] / f"schedule/hir_{name}.py"
    module = cli.load_authored_ir(str(source))
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()), analysis=("memory", "sync")
    )

    def reject(*args, **kwargs):
        raise AssertionError("lowering repeated instruction admission")

    monkeypatch.setattr(schedule, "check_call", reject)
    monkeypatch.setattr(schedule.instruction, "check_call", reject)
    lowered = passes_transforms.CudaLowering(
        typeinfer.TypeInferContext(module=result.module, function=result.function, owner=result.function),
    ).run()
    statements = _RetainedStatements()
    statements.visit(lowered.body)
    assert not any(loop.induction_var.name.startswith("o_") for loop in statements.loops)
    issued = [stmt for stmt in statements.statements if isinstance(stmt.callable, nn.TiledMma)]
    assert len(issued) == issues
    for stmt in issued:
        for arg in stmt.args:
            value = statements.bindings.get(id(arg), arg)
            if isinstance(value, core.Allocate):
                continue
            for node in core.collect_exprs(value):
                if isinstance(node, expr.Call) and isinstance(node.target, tensor.Slice):
                    assert all(
                        expr.static_dim_value(start) is not None for start in node.args[1].elements
                    )


@pytest.mark.parametrize("nested", [False, True])
def test_retained_caller_refuses_before_transfer(nested):
    name = "retained_caller_returns_output_via_relay.py" if nested else "retained_caller_returns_output.py"
    module = cli.load_authored_ir(str(Path(__file__).parent / name))
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()), analysis=("memory", "sync")
    )
    with patch.object(
        transforms.TirBuilder, "transfer", autospec=True, side_effect=transforms.TirBuilder.transfer
    ) as copy:
        with pytest.raises(transforms.LoweringError, match="cannot be placed"):
            finalize(result)
    copy.assert_not_called()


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
