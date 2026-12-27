"""Storage-plan contracts checked through focused IR assertions."""

from pathlib import Path

import pytest

from tilefoundry import analysis, cli, target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, dim, expr, types
from tilefoundry.ir.hir import tensor
from tilefoundry.passes import transforms
from tilefoundry_nvidia import cuda


def storage_plan(name):
    source = Path(__file__).parents[1] / "fixtures/schedule/hir" / f"{name}.py"
    if name == "captured_insert_update":
        source = Path(__file__).with_name("captured_insert_update.py")
    module = cli.load_authored_ir(str(source))
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis="memory")
    return transforms.StoragePlan(result.function, valuation.Context(result.module, result.function))


@pytest.mark.parametrize("required,offsets", ((1, (0, 48)), (128, (0, 128))))
def test_staged_storage_answer_reserves_two_aligned_physical_slots(monkeypatch, required, offsets):
    inherited = cuda.Target.get_facts

    def get_facts(self, facts_type, query=None):
        if facts_type is target.AddressAlignmentFacts and query.type.storage is expr.StorageKind.SMEM:
            return target.AddressAlignmentFacts(required)
        return inherited(self, facts_type, query)

    monkeypatch.setattr(cuda.Target, "get_facts", get_facts)
    plan = storage_plan("smem_padded_stages")
    staged = next(
        node
        for node in core.collect_exprs(plan.function.body)
        if isinstance(node, expr.Call) and getattr(node.target, "buffers", 1) == 2
    )
    answer = plan.answers[core.SSAValue(staged)]
    assert answer.partner is None
    assert answer.offsets == offsets
    assert answer.refusal is None


def test_captured_update_keeps_carry_ties_and_requires_its_window_copy():
    plan = storage_plan("captured_insert_update")
    values = core.collect_exprs(plan.function.body)
    (loop,) = (value for value in values if isinstance(value, core.LoopRegion))
    (insert,) = (
        value
        for value in values
        if isinstance(value, expr.Call) and isinstance(value.target, tensor.InsertSlice)
    )
    for source, kind, destination in (
        (loop.params[0], analysis.AliasKind.CARRY_INIT, loop.args[0]),
        (loop.yield_values[0], analysis.AliasKind.CARRY_YIELD, loop.params[0]),
        (insert, analysis.AliasKind.INSERT_SLICE, insert.args[0]),
    ):
        answer = plan.answers[core.SSAValue(source)]
        assert any(
            alias.kind is kind and alias.target == core.SSAValue(destination) for alias in answer.aliases
        )
        assert answer.refusal is None
    update = plan.answers[core.SSAValue(insert.args[1])]
    assert not any(
        alias.kind is analysis.AliasKind.WINDOW and alias.target == core.SSAValue(insert)
        for alias in update.aliases
    )
    assert plan.answers[core.SSAValue(insert)].partner == core.SSAValue(loop.params[0])


@pytest.mark.parametrize(
    ("bits", "starts", "offset"), ((2, (8, 16), 528), (3, (16, 0), 1024), (3, (0, 16), 16))
)
def test_swizzled_window_retains_its_full_offset(bits, starts, offset):
    source_type = types.TensorType(
        (32, 64),
        expr.DType.bf16,
        types.ComposedLayout(types.Swizzle(bits, 3, 3), 0, types.Layout((32, 64), (64, 1))),
        expr.StorageKind.SMEM,
    )
    source = expr.Var("source", type=source_type)
    function = core.Function.from_parts(name="window", params=(source,), body=source, return_type=source_type)
    plan = transforms.StoragePlan(function)
    desired = types.TensorType(
        (16, 16),
        expr.DType.bf16,
        types.ComposedLayout(types.Swizzle(bits, 3, 3), 0, types.Layout((16, 16), (64, 1))),
        expr.StorageKind.SMEM,
    )
    coordinates = tuple(dim.i64_const(start) for start in starts)
    actual_starts, actual = plan.window(source, desired, coordinates)
    assert actual_starts == coordinates
    assert actual.layout.offset == offset
    assert actual.layout.inner == source_type.layout.inner


@pytest.mark.parametrize("producer", ("materialization", "issue_window", "view"))
def test_a_view_stores_its_unit_mode_at_stride_zero_over_the_same_addresses(producer):
    f32, smem = expr.DType.f32, expr.StorageKind.SMEM
    source = expr.Var("source", type=types.TensorType((4, 32), f32, types.Layout((4, 32)), smem))
    function = core.Function.from_parts(name="rows", params=(source,), body=source, return_type=source.type)
    plan = transforms.StoragePlan(function)
    row = types.Layout((1, 32), (32, 1))
    desired = types.TensorType((1, 32), f32, row, smem)
    starts = (dim.i64_const(2), dim.i64_const(0))
    if producer == "materialization":
        view = plan.materialization(transforms.View(source, starts, (1, 32), desired), source, ())
    elif producer == "issue_window":
        placed = types.TensorType((1, 32), f32, types.Layout((1, 32)), smem)
        view = plan.issue_window(source, placed, starts, ())
    else:
        view = plan.view(0, None, desired)
    assert view.target.layout == view.type.layout == types.Layout((1, 32), (0, 1))
    assert [view.type.layout((0, j)) for j in range(32)] == [row((0, j)) for j in range(32)]


@pytest.mark.parametrize(
    "outer, offset, addresses",
    (
        (types.Layout((1, 8)), 0, range(0, 8)),
        (types.Layout((1, 8)), 8, range(8, 16)),
        (types.Layout((1, 8), (0, 2)), 0, range(0, 16, 2)),
    ),
    ids=("offset_0", "offset_8", "outer_stride_2"),
)
def test_a_view_keeps_the_addresses_of_a_composed_inner_layout(outer, offset, addresses):
    """The inner reads ``offset + outer(c)``, which can reach a coordinate of its unit mode."""
    composed = types.ComposedLayout(types.Layout((1, 8), (8, 1)), offset, outer)
    desired = types.TensorType((1, 8), expr.DType.f32, composed, expr.StorageKind.SMEM)
    source = expr.Var("source", type=desired)
    function = core.Function.from_parts(name="row", params=(source,), body=source, return_type=desired)
    view = transforms.StoragePlan(function).view(0, None, desired)
    assert view.target.layout == view.type.layout
    assert [view.type.layout((0, j)) for j in range(8)] == list(addresses)


def test_loop_induction_cannot_escape_the_builder_region():
    builder = transforms.TirBuilder([transforms.TirScope()])
    induction = expr.Var("k", type=types.TensorType.from_umat_scalar())
    bounds = (induction, dim.i64_const(0), dim.i64_const(4), dim.i64_const(1))
    with pytest.raises(transforms.LoweringError, match="value 'k' escapes region mesh"):
        with builder.region(loop=bounds) as region:
            region.result = induction
