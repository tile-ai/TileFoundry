"""Child-entry VJP: independent gradients, saved ownership, loops, and interface checks."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
import torch

from tests.core._corpus import reload
from tests.core.fixtures.autodiff import kcp_vjp as fixture
from tilefoundry import core, inspection, runtime, verifier
from tilefoundry.dsl import Mesh
from tilefoundry.interfaces import autodiff, evaluator, typeinfer
from tilefoundry.ir import core as ir_core
from tilefoundry.ir import expr, types, utils
from tilefoundry.ir.hir import math, sharding, tensor
from tilefoundry.passes.transforms import differentiate

X = torch.tensor([2.0, 3.0], dtype=torch.float32)
DO = torch.tensor([5.0, 7.0], dtype=torch.float32)
BASES = (torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), DO)


def loaded(module: ir_core.Module):
    return module.load(runtime.DictResource({}))


def global_tensor(value) -> torch.Tensor:
    assert isinstance(value, core.ShardTensor)
    return value.to_global().tensor


def assert_exact(value, expected: torch.Tensor) -> None:
    torch.testing.assert_close(global_tensor(value), expected, rtol=0, atol=0)


def evaluate_vjp(x: torch.Tensor, do: torch.Tensor):
    module = fixture.KCP
    return evaluator.evaluate(
        module.lookup("vjp"),
        fixture.split_input(do),
        fixture.split_input(x),
        fixture.full_input(x * x),
        context=evaluator.EvaluateContext(module=module),
    )


def test_fixture_forward_and_backward_match_independent_autograd() -> None:
    assert_exact(evaluator.evaluate(fixture.KCP, fixture.split_input(X)), torch.tensor([4.0, 21.0]))
    for cotangent in BASES:
        assert_exact(evaluate_vjp(X, cotangent), fixture.autograd_kcp(X, cotangent))


def test_local_ops_reject_a_global_logical_input() -> None:
    with pytest.raises(evaluator.EvalError, match="per-placement ShardTensor"):
        evaluator.evaluate(fixture.KCP, X)


def test_custom_ops_have_no_autodiff_registration() -> None:
    custom = (fixture.Summary, fixture.Recur, fixture.BwdSummary, fixture.BwdRecur)
    assert not any(autodiff.registry.has(op) for op in custom)
    assert autodiff.registry.has(fixture.TransposeSummary)
    assert autodiff.registry.has(fixture.TransposeRecur)


def shard_attrs(type_: types.TensorType) -> tuple:
    shard = types.shard_layout_of(type_.layout)
    return () if shard is None else shard.attrs


def test_saved_declarations_preserve_full_distributed_types() -> None:
    vjp = fixture.KCP.lookup("vjp")
    x, hm_all = (param.type for param in vjp.params[1:])
    assert x.shape == (2,)
    assert x.dtype is expr.DType.f32
    assert x.storage is expr.StorageKind.GMEM
    assert shard_attrs(x) == (types.Split(0),)
    assert core.local_type(x).shape == (1,)
    assert hm_all.shape == (2,)
    assert hm_all.dtype is expr.DType.f32
    assert hm_all.storage is expr.StorageKind.GMEM
    assert shard_attrs(hm_all) == ()
    assert utils.tensor_bytes(core.local_type(x)) == 4
    assert utils.tensor_bytes(core.local_type(hm_all)) == 8


def run_generated(
    module: ir_core.Module, x: torch.Tensor, do: torch.Tensor, *, wrt=("x",), recompute=()
):
    forward, backward = differentiate.differentiate(module, wrt=wrt, recompute=recompute)
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(x))
    result, saved = produced[:-1], produced[-1]
    assert len(result) == 1
    gradient = evaluator.evaluate(loaded(backward), fixture.split_input(do), saved)
    return forward, backward, result[0], saved, gradient


@pytest.mark.parametrize("recompute", [(), ("KCP:hm_all",)], ids=["retain", "recompute"])
def test_custom_vjp_matches_all_cotangents(recompute) -> None:
    for cotangent in BASES:
        _, _, y, _, dx = run_generated(fixture.KCP, X, cotangent, recompute=recompute)
        assert_exact(y, torch.tensor([4.0, 21.0]))
        assert_exact(dx, fixture.autograd_kcp(X, cotangent))


def custom_backward(module: ir_core.Module) -> ir_core.Function:
    return next(function for function in module.functions if function.name == "vjp")


def collect(module: ir_core.Module, op_type: type) -> list[expr.Call]:
    return [
        value
        for each in ir_core.module_definition_order(module)
        for function in each.functions
        for value in ir_core.collect_exprs(function.body)
        if isinstance(value, expr.Call) and isinstance(value.target, op_type)
    ]


def test_custom_path_retains_authored_ops_and_all_gather() -> None:
    forward, backward = differentiate.differentiate(fixture.KCP, wrt=("x",))
    assert collect(forward, fixture.Summary)
    assert collect(forward, fixture.Recur)
    assert collect(backward, fixture.BwdSummary)
    assert collect(backward, fixture.BwdRecur)
    assert not collect(backward, fixture.TransposeSummary)
    assert not collect(backward, fixture.TransposeRecur)
    gathers = [
        call
        for call in collect(backward, sharding.Reshard)
        if shard_attrs(call.args[0].type) == (types.Split(0),)
    ]
    assert len(gathers) == 1
    assert shard_attrs(gathers[0].type) == ()
    assert not any(
        shard_attrs(call.args[0].type) == (types.Partial("sum"),)
        and shard_attrs(call.type) == (types.Split(0),)
        for call in collect(backward, sharding.Reshard)
    )
    assert custom_backward(backward).return_type == fixture.KCP.entry_function().params[0].type


def test_retain_and_recompute_save_distinct_owned_values() -> None:
    retained, _, _, saved, _ = run_generated(fixture.KCP, X, DO)
    rows = differentiate.saved_values(retained)
    assert [row.name for row in rows] == ["x", "hm_all"]
    assert rows[0].type == fixture.KCP.lookup("vjp").params[1].type
    assert rows[1].type == fixture.KCP.lookup("vjp").params[2].type
    assert len(saved) == 2
    assert isinstance(saved[0], core.ShardTensor) and not saved[0].is_global
    assert isinstance(saved[1], torch.Tensor)
    torch.testing.assert_close(saved[1], X * X, rtol=0, atol=0)
    assert [piece.shape for _, piece in saved[0].tensor] == [(1,), (1,)]

    recomputed, _, _, saved, _ = run_generated(fixture.KCP, X, DO, recompute=("KCP:hm_all",))
    rows = differentiate.saved_values(recomputed)
    assert [row.name for row in rows] == ["x", "hm"]
    assert rows[1].type.shape == (2,)
    assert shard_attrs(rows[1].type) == (types.Split(0),)
    assert isinstance(saved[1], core.ShardTensor) and not saved[1].is_global
    assert [piece.shape for _, piece in saved[1].tensor] == [(1,), (1,)]
    for index, (_, piece) in enumerate(saved[1].tensor):
        torch.testing.assert_close(piece, (X * X)[index : index + 1], rtol=0, atol=0)


def test_roundtrip_retains_helpers_and_backward_only_ops() -> None:
    forward, backward = differentiate.differentiate(fixture.HelperKCP, wrt=("x",))
    text = inspection.as_script((forward, backward))
    restored_modules = []
    for generated in (forward, backward):
        restored = reload(text, generated.name)
        assert inspection.as_script(restored) == inspection.as_script(generated)
        assert custom_backward(restored).body is not None
        assert "backward_helper" in restored.children
        assert collect(restored, fixture.BwdRecur)
        restored_modules.append(restored)
    restored_forward, restored_backward = restored_modules
    produced = evaluator.evaluate(loaded(restored_forward), fixture.split_input(X))
    gradient = evaluator.evaluate(loaded(restored_backward), fixture.split_input(DO), produced[-1])
    assert_exact(gradient, fixture.autograd_kcp(X, DO))


def three_call_math(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    for _ in range(3):
        x = fixture.forward_math(x * scale)[0]
    return x


def three_call_gradients(x: torch.Tensor, scale: torch.Tensor, do: torch.Tensor):
    trained_x = x.clone().requires_grad_(True)
    trained_scale = scale.clone().requires_grad_(True)
    y = three_call_math(trained_x, trained_scale)
    return torch.autograd.grad(y, (trained_x, trained_scale), do)


@pytest.mark.parametrize("recompute", [(), ("KCP:hm_all",)], ids=["retain", "recompute"])
def test_reverse_outer_loop_saved_rows_and_gradients(recompute) -> None:
    generator = torch.Generator().manual_seed(17)
    x = torch.rand((2,), generator=generator, dtype=torch.float32) + 0.25
    scale = torch.rand((2,), generator=generator, dtype=torch.float32) + 0.5
    do = torch.rand((2,), generator=generator, dtype=torch.float32) + 0.125
    forward, backward = differentiate.differentiate(
        fixture.ThreeCall, wrt=("x", "scale"), recompute=recompute
    )
    produced = evaluator.evaluate(
        loaded(forward), fixture.split_input(x), fixture.split_input(scale)
    )
    y, saved = produced[0], produced[-1]
    gradients = evaluator.evaluate(loaded(backward), fixture.split_input(do), saved)
    expected = three_call_gradients(x, scale, do)
    torch.testing.assert_close(global_tensor(y), three_call_math(x, scale), rtol=1e-6, atol=1e-6)
    for actual, wanted in zip(gradients, expected, strict=True):
        torch.testing.assert_close(global_tensor(actual), wanted, rtol=1e-6, atol=1e-6)

    rows = differentiate.saved_values(forward)
    varying = [row for row in rows if row.type.shape[:1] == (3,)]
    assert len(varying) == 3
    for row in varying:
        assert row.type.shape[1:] == (2,)
        if isinstance(row.type.layout, types.ShardLayout):
            assert core.local_type(row.type).shape == (3, 1)
            assert shard_attrs(row.type) == (types.Split(1),)
        else:
            assert core.local_type(row.type).shape == (3, 2)
    invariant = next(row for row in rows if row.name == "scale")
    assert invariant.type.shape == (2,)
    assert shard_attrs(invariant.type) == (types.Split(0),)
    expected_inputs = []
    expected_summaries = []
    expected_carries = [x.clone()]
    current = x
    for _ in range(3):
        current = current * scale
        expected_inputs.append(current.clone())
        expected_summaries.append((current * current).clone())
        current = fixture.forward_math(current)[0]
        expected_carries.append(current.clone())
    for row in varying:
        position = rows.index(row)
        stored = saved[position]
        if row.name.startswith("kcp.saved") and not recompute:
            assert isinstance(stored, torch.Tensor)
            assert torch.equal(stored, torch.stack(expected_summaries))
            continue
        assert isinstance(stored, core.ShardTensor) and not stored.is_global
        for index, (_, local) in enumerate(stored.tensor):
            expected = torch.stack([value[index : index + 1] for value in expected_inputs])
            summaries = torch.stack([value[index : index + 1] for value in expected_summaries])
            carries = torch.stack([value[index : index + 1] for value in expected_carries[:-1]])
            assert (
                torch.equal(local, expected)
                or torch.equal(local, summaries)
                or torch.equal(local, carries)
            )


def test_consumer_only_recompute_retains_the_gathered_operand() -> None:
    source = fixture.ConsumerKCP
    forward, backward, y, saved, gradient = run_generated(source, X, DO, recompute=("ConsumerKCP:recur",))
    assert_exact(y, fixture.forward_math(X)[0])
    assert_exact(gradient, fixture.autograd_kcp(X, DO))
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all"]
    torch.testing.assert_close(saved[1], X * X, rtol=0, atol=0)
    assert len(collect(backward, fixture.Recur)) == 1
    assert not collect(backward, fixture.Summary)
    assert len([
        call for call in collect(backward, sharding.Reshard)
        if shard_attrs(call.args[0].type) == (types.Split(0),)
    ]) == 1


def test_shared_recompute_uses_one_gather_for_two_requested_values() -> None:
    forward, backward, y, saved, gradient = run_generated(
        fixture.ConsumerKCP,
        X,
        DO,
        recompute=("ConsumerKCP:recur", "ConsumerKCP:hm_all"),
    )
    assert_exact(y, fixture.forward_math(X)[0])
    assert_exact(gradient, fixture.autograd_kcp(X, DO))
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm"]
    counts = {"gather": 0}
    original = evaluator.registry.require(sharding.Reshard)

    def counted(ctx):
        counts["gather"] += 1
        return original(ctx)
    evaluator.registry.entries[sharding.Reshard] = counted
    try:
        evaluator.evaluate(loaded(backward), fixture.split_input(DO), saved)
    finally:
        evaluator.registry.entries[sharding.Reshard] = original
    assert counts["gather"] == 2
    restored = reload(inspection.as_script((forward, backward)), backward.name)
    restored_gradient = evaluator.evaluate(loaded(restored), fixture.split_input(DO), saved)
    assert_exact(restored_gradient, fixture.autograd_kcp(X, DO))
    assert len([
        call for call in collect(backward, sharding.Reshard)
        if shard_attrs(call.args[0].type) == (types.Split(0),)
        and shard_attrs(call.type) == ()
    ]) == 2
    recompute = next(function for function in backward.functions if function.name == "recompute_saved")
    assert len([
        call for call in ir_core.collect_exprs(recompute.body)
        if isinstance(call, expr.Call) and isinstance(call.target, sharding.Reshard) and shard_attrs(call.type) == ()
    ]) == 1
    saved_call = next(
        node for node in ir_core.collect_exprs(backward.entry_function().body)
        if isinstance(node, expr.Call) and node.target == ir_core.FunctionRef((), "recompute_saved")
    )
    assert saved_call.args == (backward.entry_function().params[-1],)


def test_unrequested_downstream_selector_does_not_create_demand() -> None:
    source = fixture.KCP
    forward, backward = differentiate.differentiate(source, wrt=("x",), recompute=("KCP:recur",))
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all"]
    assert not collect(backward, fixture.Recur)
    assert not collect(backward, fixture.Summary)


def checked_module(module: ir_core.Module) -> ir_core.Module:
    for function in module.functions:
        typeinfer.infer_function(
            function,
            typeinfer.TypeInferContext(module=module, function=function, target=module.target),
        )
        verifier.verify_function(function, module=module)
    return module


def function(name, params, body, return_type):
    return ir_core.Function.from_parts(name=name, params=params, body=body, return_type=return_type)


def test_distinct_structurally_equal_saved_values_use_identity_slots() -> None:
    template = fixture.GroupedKCP
    tensor_type = template.entry_function().params[0].type
    scalar_type = autodiff.scalar(0.0, expr.DType.f32).type
    z = expr.Var(name="z", type=scalar_type)
    marker = function(
        "marker", (z,),
        autodiff.build("clamp", autodiff.build("div", autodiff.scalar(1.0, expr.DType.f32), z), min_val=0.0, max_val=1.0),
        scalar_type,
    )
    def marked(name, value):
        return expr.Call(
            type=scalar_type, target=ir_core.FunctionRef((), "marker"),
            args=(autodiff.scalar(value, expr.DType.f32),),
            metadata=(expr.BindingMetadata(name=name),),
        )
    left, right = marked("left", -0.0), marked("right", 0.0)
    assert left is not right and left == right
    x, dy = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy"))
    lp, rp = (expr.Var(name=name, type=scalar_type) for name in ("left", "right"))
    forward = function("forward", (x,), autodiff.build("mul", x, autodiff.build("add", left, right)), tensor_type)
    vjp = function("vjp", (dy, lp, rp), autodiff.build("mul", dy, autodiff.build("add", lp, rp)), tensor_type)
    module = checked_module(replace(template, name="SignedSlots", functions=(marker, forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    assert len(differentiate.saved_values(forward)) == 2
    torch.testing.assert_close(gradient, DO, rtol=0, atol=0)


def test_top_level_recompute_uses_retained_unselected_operands() -> None:
    template = fixture.GroupedKCP
    tensor_type = template.entry_function().params[0].type
    x, dy, saved = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "hm"))
    hm = replace(autodiff.build("mul", x, x), metadata=(expr.BindingMetadata(name="hm"),))
    forward = function("forward", (x,), autodiff.build("mul", hm, x), tensor_type)
    vjp = function(
        "vjp", (dy, saved),
        autodiff.build("mul", autodiff.build("mul", dy, saved), autodiff.scalar(3.0, tensor_type.dtype)),
        tensor_type,
    )
    module = checked_module(replace(template, name="Cube", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("x",), recompute=("Cube:hm",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**3, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert len(differentiate.saved_values(forward)) == 1


def test_recompute_rebuilds_literal_operands() -> None:
    template = fixture.GroupedKCP
    tensor_type = template.entry_function().params[0].type
    x, dy, saved = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "h"))
    h = replace(autodiff.build("mul", autodiff.scalar(2.0, tensor_type.dtype), x), metadata=(expr.BindingMetadata(name="h"),))
    forward = function("forward", (x,), autodiff.build("mul", h, x), tensor_type)
    vjp = function("vjp", (dy, saved), autodiff.build("mul", autodiff.scalar(2.0, tensor_type.dtype), autodiff.build("mul", dy, saved)), tensor_type)
    module = checked_module(replace(template, name="Double", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("x",), recompute=("Double:h",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(2 * trained**2, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_named_tuple_saved_request_rebuilds_from_saved_leaves() -> None:
    template = fixture.GroupedKCP
    tensor_type = template.entry_function().params[0].type
    x, dy, pair = (expr.Var(name=name, type=tensor_type if name != "pair" else types.TupleType((tensor_type, tensor_type))) for name in ("x", "dy", "pair"))
    value = replace(expr.Tuple(type=pair.type, elements=(x, x)), metadata=(expr.BindingMetadata(name="pair"),))
    forward = function("forward", (x,), autodiff.build("mul", autodiff.build("tuple_get_item", value, autodiff.scalar(0, expr.DType.i64)), x), tensor_type)
    vjp = function("vjp", (dy, pair), autodiff.build("mul", autodiff.scalar(2.0, tensor_type.dtype), autodiff.build("mul", dy, autodiff.build("tuple_get_item", pair, autodiff.scalar(0, expr.DType.i64)))), tensor_type)
    module = checked_module(replace(template, name="NamedTuple", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**2, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_nested_tuple_saved_request_rebuilds_all_levels() -> None:
    tensor_type = fixture.GroupedKCP.entry_function().params[0].type
    pair_type = types.TupleType((tensor_type, types.TupleType((tensor_type,))))
    pair, dy = (expr.Var(name=name, type=pair_type if name == "p" else tensor_type) for name in ("p", "dy"))
    first = tensor.get_item(pair, 0, tensor_type)
    second = tensor.get_item(tensor.get_item(pair, 1, pair_type.fields[1]), 0, tensor_type)
    forward = function("forward", (pair,), autodiff.build("mul", first, second), tensor_type)
    vjp = function(
        "vjp", (dy, pair),
        expr.Tuple((
            autodiff.build("mul", dy, second),
            expr.Tuple((autodiff.build("mul", dy, first),), type=pair_type.fields[1]),
        ), type=pair_type),
        pair_type,
    )
    module = checked_module(replace(fixture.GroupedKCP, name="NestedTuple", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("p",))
    produced = evaluator.evaluate(loaded(forward), (X, (X,)))
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    a, b = X.clone().requires_grad_(True), X.clone().requires_grad_(True)
    expected = torch.autograd.grad(a * b, (a, b), DO)
    torch.testing.assert_close(gradient[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(gradient[1][0], expected[1], rtol=0, atol=0)


def test_named_nested_tuple_in_region_rebuilds_from_captured_values() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    x, xi, dy = (expr.Var(name=name, type=tensor_type) for name in ("x", "xi", "dy"))
    pair_type = types.TupleType((tensor_type, types.TupleType((tensor_type,))))
    pair = expr.Tuple((xi, expr.Tuple((xi,), type=pair_type.fields[1])), type=pair_type)
    pair = replace(pair, metadata=(expr.BindingMetadata(name="p"),))
    saved = expr.Var(name="p", type=pair_type)
    first = tensor.get_item(saved, 0, tensor_type)
    second = tensor.get_item(tensor.get_item(saved, 1, pair_type.fields[1]), 0, tensor_type)
    forward = function("forward", (x,), ir_core.MeshRegion(
        mesh=fixture.KCP.entry_function().body.mesh, args=(x,), params=(xi,),
        body=autodiff.build("mul", tensor.get_item(pair, 0, tensor_type), tensor.get_item(tensor.get_item(pair, 1, pair_type.fields[1]), 0, tensor_type)), type=tensor_type,
    ), tensor_type)
    vjp = function("vjp", (dy, saved), autodiff.build("mul", dy, autodiff.build("add", first, second)), tensor_type)
    module = checked_module(replace(
        fixture.PartialKCP, name="RegionTuple", functions=(forward, vjp)
    ))
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**2, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_function_scope_recompute_memoizes_shared_selected_values() -> None:
    tensor_type = fixture.GroupedKCP.entry_function().params[0].type
    x, dy, saved = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "h"))
    u = replace(autodiff.build("mul", x, x), metadata=(expr.BindingMetadata(name="u"),))
    h = replace(autodiff.build("mul", u, u), metadata=(expr.BindingMetadata(name="h"),))
    forward = function("forward", (x,), autodiff.build("mul", h, x), tensor_type)
    vjp = function(
        "vjp", (dy, saved),
        autodiff.build("mul", autodiff.scalar(5.0, tensor_type.dtype), autodiff.build("mul", dy, saved)),
        tensor_type,
    )
    module = checked_module(replace(fixture.GroupedKCP, name="SharedCube", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(
        module, wrt=("x",), recompute=("SharedCube:u", "SharedCube:h")
    )
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**5, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    squares = [
        node for node in ir_core.collect_exprs(backward.entry_function().body)
        if isinstance(node, expr.Call) and isinstance(node.target, math.Binary) and node.target.kind.value == "mul"
    ]
    assert len(squares) == 2
    assert squares[0] is squares[1].args[0] is squares[1].args[1]


def test_recomputed_register_dependency_is_planned_before_backward() -> None:
    module = fixture.ConsumerKCP
    entry = module.entry_function()
    region = entry.body
    call = region.body
    coordinate = call.args[-1]
    shifted = replace(
        autodiff.build("add", coordinate, autodiff.scalar(0, coordinate.type.dtype)),
        metadata=(expr.BindingMetadata(name="offset"),),
    )
    changed = replace(call, args=(*call.args[:-1], shifted))
    module = checked_module(replace_function(module, replace(entry, body=replace(region, body=changed))))
    forward, backward, y, saved, gradient = run_generated(
        module, X, DO, recompute=("ConsumerKCP:recur",)
    )
    assert_exact(gradient, fixture.autograd_kcp(X, DO))
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all", "offset"]


def test_named_child_function_call_is_refused_at_the_hir_boundary() -> None:
    module = fixture.HelperKCP
    vjp = module.lookup("vjp")
    body, call = vjp.body, vjp.body.body
    target = ir_core.FunctionRef(("backward_helper",), "local_backward")
    module = replace_function(module, replace(vjp, body=replace(body, body=replace(call, target=target))))
    checked_module(module)
    with pytest.raises(ValueError, match="HIR call must name the child instance's entry"):
        differentiate.differentiate(module, wrt=("x",))


def test_retained_indexed_child_keeps_its_entry_and_callable_slot() -> None:
    module = fixture.HelperKCP
    vjp = module.lookup("vjp")
    body, call = vjp.body, vjp.body.body
    child = module.children["backward_helper"]
    target = ir_core.FunctionRef(("backward_helper", 0))
    module = replace_function(module, replace(vjp, body=replace(body, body=replace(call, target=target))))
    unused = replace(child, name="UnusedBackwardOnly")
    module = replace(module, children={"backward_helper": (child, unused)})
    checked_module(module)
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    assert len(backward.children["backward_helper"]) == 2
    retained = backward.children["backward_helper"][0]
    assert retained.entry_function().body is not None
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(X))
    gradient = evaluator.evaluate(loaded(backward), fixture.split_input(DO), produced[-1])
    assert_exact(gradient, fixture.autograd_kcp(X, DO))
    inspection.as_script((forward, backward))


@pytest.mark.parametrize("kind", ["dynamic", "nested", "entryless"])
def test_raw_child_paths_execute_and_roundtrip(kind: str) -> None:
    template = fixture.GroupedKCP
    tensor_type = template.entry_function().params[0].type
    dy, x, arg = (expr.Var(name=name, type=tensor_type) for name in ("dy", "x", "arg"))
    leaf = ir_core.Module(
        name="Leaf",
        functions=(function("apply", (arg,), autodiff.build("mul", arg, autodiff.scalar(2.0, tensor_type.dtype)), tensor_type),),
        entry="apply",
        target=template.target,
        topologies=template.topologies,
    )
    if kind == "dynamic":
        children = {"helper": (leaf, leaf)}
        target = ir_core.FunctionRef(("helper", None))
        args = (autodiff.scalar(1, expr.DType.i64), dy)
    elif kind == "nested":
        middle = replace(ir_core.Module(name="Middle", functions=()), children={"leaf": leaf})
        children = {"middle": middle}
        target = ir_core.FunctionRef(("middle", "leaf"))
        args = (dy,)
    else:
        library = replace(leaf, name="Library", entry=None)
        children = {"lib": library}
        target = ir_core.FunctionRef(("lib",), "apply")
        args = (dy,)
    vjp = function("vjp", (dy, x), expr.Call(target, args, type=tensor_type), tensor_type)
    module = checked_module(replace(template, name=f"Raw{kind.title()}", children=children, functions=(template.entry_function(), vjp)))
    if kind == "entryless":
        with pytest.raises(ValueError, match="HIR call must name the child instance's entry"):
            differentiate.differentiate(module, wrt=("x",))
        return
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    owner, _ = ir_core.resolve(backward, target)
    assert owner.lookup("apply").body is not None
    if kind == "dynamic":
        assert backward.children["helper"][0] is backward.children["helper"][1]
    elif kind == "entryless":
        assert backward.children["lib"].entry is None
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    torch.testing.assert_close(gradient, 2 * DO, rtol=0, atol=0)
    text = inspection.as_script((forward, backward))
    restored = reload(text, backward.name)
    restored_gradient = evaluator.evaluate(loaded(restored), DO, produced[-1])
    torch.testing.assert_close(restored_gradient, gradient, rtol=0, atol=0)


def test_two_nested_entries_get_distinct_aliases_and_gradients() -> None:
    tensor_type = fixture.GroupedKCP.entry_function().params[0].type
    dy, x = (expr.Var(name=name, type=tensor_type) for name in ("dy", "x"))
    modules = []
    for name, factor in (("left", 2.0), ("right", 3.0)):
        arg = expr.Var(name="z", type=tensor_type)
        modules.append(ir_core.Module(
            name=name,
            functions=(function("apply", (arg,), autodiff.build("mul", arg, autodiff.scalar(factor, tensor_type.dtype)), tensor_type),),
            entry="apply", target=fixture.GroupedKCP.target, topologies=(),
        ))
    middle = ir_core.Module(name="Middle", functions=(), children=dict(zip(("left", "right"), modules, strict=True)))
    unused = ir_core.Module(name="Unused", functions=(), children={})
    calls = [expr.Call(ir_core.FunctionRef(("middle", name)), (dy,), type=tensor_type) for name in ("left", "right")]
    vjp = function("vjp", (dy, x), autodiff.build("add", *calls), tensor_type)
    forward_body = autodiff.build("mul", x, autodiff.scalar(5.0, tensor_type.dtype))
    forward_function = function("forward", (x,), forward_body, tensor_type)
    module = checked_module(replace(
        fixture.GroupedKCP, name="AliasCollision", children={"retained_0": unused, "middle": middle},
        functions=(forward_function, vjp),
    ))
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    assert backward.children["retained_1"].name == "left"
    assert backward.children["retained_2"].name == "right"
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    torch.testing.assert_close(gradient, 5 * DO, rtol=0, atol=0)


def test_generated_forward_is_not_rediscovered_after_roundtrip() -> None:
    forward, backward = differentiate.differentiate(fixture.GroupedKCP, wrt=("x",))
    text = inspection.as_script((forward, backward))
    restored_forward = reload(text, forward.name)
    restored_backward = reload(text, backward.name)
    for generated in (restored_forward, restored_backward):
        with pytest.raises(ValueError, match="generated|second derivative"):
            differentiate.differentiate(generated, wrt=("x",))
    produced = evaluator.evaluate(loaded(restored_forward), X)
    gradient = evaluator.evaluate(loaded(restored_backward), DO, produced[-1])
    torch.testing.assert_close(gradient, 2 * DO, rtol=0, atol=0)


def test_name_suffix_does_not_mark_an_authored_module() -> None:
    module = replace(fixture.GroupedKCP, name="OrdinaryForward")
    assert module.metadata.get("autodiff") is None
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    torch.testing.assert_close(gradient, 2 * DO, rtol=0, atol=0)


def test_nested_constant_owner_cannot_move_its_resource_path() -> None:
    tensor_type = fixture.GroupedKCP.entry_function().params[0].type
    weight = expr.Var(name="w", type=tensor_type, is_const=True)
    dy, x = (expr.Var(name=name, type=tensor_type) for name in ("dy", "x"))
    leaf = ir_core.Module(
        name="WeightedLeaf",
        functions=(function("apply", (weight, dy), autodiff.build("mul", weight, dy), tensor_type),),
        entry="apply", target=fixture.GroupedKCP.target, topologies=(),
    )
    middle = ir_core.Module(name="WeightedMiddle", functions=(), children={"leaf": leaf})
    vjp = function(
        "vjp", (dy, x), expr.Call(ir_core.FunctionRef(("middle", "leaf")), (dy,), type=tensor_type),
        tensor_type,
    )
    module = checked_module(replace(
        fixture.GroupedKCP, name="WeightedNested", children={"middle": middle},
        functions=(fixture.GroupedKCP.entry_function(), vjp),
    ))
    with pytest.raises(ValueError, match="owns constants"):
        differentiate.differentiate(module, wrt=("x",))


def test_empty_vjp_result_keeps_one_intact_call() -> None:
    _, backward = differentiate.differentiate(fixture.ConstLayer, wrt=("scale",))
    ops = ir_core.collect_exprs(backward.children["kcp"].entry_function().body)
    assert sum(isinstance(node, expr.Call) and node.target == ir_core.FunctionRef((), "vjp") for node in ops) == 1


def test_palette_tensor_is_not_a_trainable_input() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f16p4)
    x = expr.Var(name="x", type=tensor_type)
    entry = function("forward", (x,), x, tensor_type)
    module = checked_module(replace(fixture.GroupedKCP, functions=(entry,)))
    with pytest.raises(ValueError, match="not a floating point tensor"):
        differentiate.differentiate(module, wrt=("x",))


def test_duplicate_saved_requests_share_one_physical_slot() -> None:
    original = fixture.KCP.lookup("vjp")
    changed = replace(original, params=(*original.params, original.params[2]))
    module = replace(fixture.KCP, functions=(fixture.KCP.entry_function(), changed))
    forward, _ = differentiate.differentiate(module, wrt=("x",))
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all"]


def test_child_const_saved_value_is_not_a_caller_argument() -> None:
    forward, backward = differentiate.differentiate(fixture.ConstLayer, wrt=("scale",))
    assert fixture.ConstKCP.entry_function().params[0].is_const
    saved = differentiate.saved_values(forward)
    assert len(saved) == 1 and saved[0].origin.startswith("call kcp")
    assert backward.children["kcp"].entry_function().return_type == types.TupleType(())
    assert backward.children["kcp"].lookup("vjp").params[1].name == "x"


def test_caller_owned_parameter_is_lifted_once() -> None:
    forward, backward, y, saved, dx = run_generated(fixture.Layer, X, DO)
    assert_exact(y, fixture.forward_math(X * 1.25)[0])
    assert_exact(dx, fixture.autograd_kcp(X * 1.25, DO) * 1.25)
    rows = differentiate.saved_values(forward)
    prepared = [row for row in rows if row.name == "prepared"]
    assert len(prepared) == 1
    assert shard_attrs(prepared[0].type) == (types.Split(0),)
    assert collect(backward, fixture.BwdRecur)


def replace_function(module: ir_core.Module, function: ir_core.Function) -> ir_core.Module:
    functions = tuple(function if each.name == function.name else each for each in module.functions)
    return replace(module, functions=functions)


def invalid_vjp(
    *, saved=None, result_kind=None, result_type=None, saved_type=None
) -> ir_core.Module:
    original = fixture.KCP
    vjp = original.lookup("vjp")
    params = list(vjp.params)
    if saved is not None:
        params[2] = replace(params[2], name=saved)
    if saved_type is not None:
        params[2] = replace(params[2], type=saved_type)
    body = vjp.body
    if result_kind == "tuple":
        result = tensor.pack((body.body, body.body))
        body = replace(body, body=result, type=result.type)
    returned = body.type if result_type is None else result_type
    changed = replace(vjp, params=tuple(params), body=body, return_type=returned)
    return replace_function(original, changed)


def scalar(dtype=expr.DType.f32, storage=expr.StorageKind.GMEM) -> types.TensorType:
    return types.TensorType.from_shape((1,), dtype=dtype, storage=storage)


def wrong_saved_mesh() -> types.TensorType:
    original = fixture.KCP.lookup("vjp").params[2].type
    split = fixture.KCP.lookup("vjp").params[1].type
    return replace(original, layout=split.layout)


INVALID = (
    pytest.param(invalid_vjp(saved_type=scalar()), "hm_all", id="saved_shape"),
    pytest.param(invalid_vjp(saved_type=scalar(dtype=expr.DType.f16)), "hm_all", id="saved_dtype"),
    pytest.param(
        invalid_vjp(saved_type=scalar(storage=expr.StorageKind.RMEM)), "hm_all", id="saved_storage"
    ),
    pytest.param(invalid_vjp(saved_type=wrong_saved_mesh()), "hm_all", id="saved_mesh"),
    pytest.param(invalid_vjp(saved="unknown"), "unknown", id="unknown_saved_name"),
    pytest.param(invalid_vjp(saved="do"), "do", id="duplicate_saved_name"),
    pytest.param(invalid_vjp(result_type=scalar()), "gradient", id="gradient_shape"),
    pytest.param(invalid_vjp(result_kind="tuple"), "gradient", id="gradient_arity"),
)


def test_sibling_mesh_saved_value_is_refused() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    mesh = Mesh((types.Topology("gpu", 2),), layout=(2,), names=("cp",))
    x, xi, dy, saved, di, si = (expr.Var(name=name, type=tensor_type) for name in ("x", "xi", "dy", "sq", "di", "si"))
    first, second = mesh[0], mesh[1]
    square = replace(autodiff.build("mul", xi, xi), metadata=(expr.BindingMetadata(name="sq"),))
    forward = function(
        "forward", (x,),
        ir_core.MeshRegion(mesh=first, args=(x,), params=(xi,), body=square, type=tensor_type),
        tensor_type,
    )
    vjp = function(
        "vjp", (dy, saved),
        ir_core.MeshRegion(mesh=second, args=(dy, saved), params=(di, si), body=autodiff.build("mul", di, si), type=tensor_type),
        tensor_type,
    )
    module = checked_module(replace(
        fixture.PartialKCP, name="SiblingMeshes", topologies=(types.Topology("gpu", 2),), functions=(forward, vjp)
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(module, wrt=("x",))


def test_independent_saved_values_use_their_own_meshes() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    mesh = Mesh(("gpu",), layout=(2,), names=("cp",))
    x, y, xi, yi = (expr.Var(name=name, type=tensor_type) for name in ("x", "y", "xi", "yi"))
    da, db, a, b = (expr.Var(name=name, type=tensor_type) for name in ("da", "db", "a", "b"))
    left, right = [], []
    for arg, local, name, rank, target in ((x, xi, "a", 0, left), (y, yi, "b", 1, right)):
        value = replace(autodiff.build("exp", local), metadata=(expr.BindingMetadata(name=name),))
        target.append(ir_core.MeshRegion(mesh=mesh[rank], args=(arg,), params=(local,), body=value, type=tensor_type))
    forward = function("forward", (x, y), tensor.pack((left[0], right[0])), types.TupleType((tensor_type, tensor_type)))
    forward = checked_module(replace(
        fixture.PartialKCP, name="IndependentMeshes", topologies=(types.Topology("gpu", 2),), functions=(forward,)
    )).entry_function()
    x, y = forward.params
    uses = []
    for cotangent, saved, rank in ((da, a, 0), (db, b, 1)):
        di, si = (expr.Var(name=name, type=tensor_type) for name in ("di", "si"))
        uses.append(ir_core.MeshRegion(
            mesh=mesh[rank], args=(cotangent, saved), params=(di, si),
            body=autodiff.build("mul", di, si), type=tensor_type,
        ))
    vjp = function("vjp", (da, db, a, b), tensor.pack(tuple(uses)), types.TupleType((tensor_type, tensor_type)))
    module = checked_module(replace(
        fixture.PartialKCP, name="IndependentMeshes", topologies=(types.Topology("gpu", 2),), functions=(forward, vjp)
    ))
    forward, backward = differentiate.differentiate(module, wrt=("x", "y"))
    produced = evaluator.evaluate(loaded(forward), X, X + 1)
    gradients = evaluator.evaluate(loaded(backward), DO, DO + 1, produced[-1])
    expected_x, expected_y = X.clone().requires_grad_(True), (X + 1).clone().requires_grad_(True)
    expected = torch.autograd.grad((expected_x.exp(), expected_y.exp()), (expected_x, expected_y), (DO, DO + 1))
    for actual, wanted in zip(gradients, expected, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_sibling_region_result_cannot_move_to_another_slice() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    mesh = Mesh((types.Topology("gpu", 2),), layout=(2,), names=("cp",))
    x, xi, dy, a, di, si = (expr.Var(name=name, type=tensor_type) for name in ("x", "xi", "dy", "a", "di", "si"))
    square = replace(autodiff.build("mul", xi, xi), metadata=(expr.BindingMetadata(name="sq"),))
    region = ir_core.MeshRegion(
        mesh=mesh[0], args=(x,), params=(xi,), body=square, type=tensor_type,
        metadata=(expr.BindingMetadata(name="a"),),
    )
    forward = function("forward", (x,), region, tensor_type)
    vjp = function(
        "vjp", (dy, a),
        ir_core.MeshRegion(mesh=mesh[1], args=(dy, a), params=(di, si), body=autodiff.build("mul", di, si), type=tensor_type),
        tensor_type,
    )
    module = checked_module(replace(
        fixture.PartialKCP, name="SiblingRegion", topologies=(types.Topology("gpu", 2),), functions=(forward, vjp)
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(module, wrt=("x",))


@pytest.mark.parametrize(("module", "parameter"), INVALID)
def test_invalid_vjp_interface_names_the_parameter(module, parameter) -> None:
    with pytest.raises(ValueError, match=parameter):
        differentiate.differentiate(module, wrt=("x",))


def test_nested_saved_capture_resolves_each_binding_in_its_own_scope() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    x, dy, saved = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "q"))
    p, pi, q = (expr.Var(name=name, type=tensor_type) for name in ("p", "p", "q"))
    a_value = replace(autodiff.build("mul", p, p), metadata=(expr.BindingMetadata(name="a"),))
    q_value = replace(autodiff.build("add", p, p), metadata=(expr.BindingMetadata(name="b"),))
    inner = ir_core.MeshRegion(
        mesh=fixture.KCP.entry_function().body.mesh,
        args=(a_value, q_value), params=(pi, q), body=autodiff.build("add", pi, q),
        type=tensor_type, metadata=(expr.BindingMetadata(name="inner"),),
    )
    outer = ir_core.MeshRegion(
        mesh=fixture.KCP.entry_function().body.mesh, args=(x,), params=(p,), body=inner, type=tensor_type,
    )
    forward = function("forward", (x,), outer, tensor_type)
    gradient = autodiff.build("mul", dy, autodiff.build("add", saved, autodiff.scalar(2.0, tensor_type.dtype)))
    vjp = function("vjp", (dy, saved), gradient, tensor_type)
    module = checked_module(replace(fixture.GroupedKCP, name="NestedCapture", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**2 + 2 * trained, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_loop_body_saved_name_is_refused() -> None:
    with pytest.raises(ValueError, match=re.escape("hm_all") + "|" + re.escape("local")):
        differentiate.differentiate(fixture.make_loop_vjp(), wrt=("x",))


def test_ambiguous_saved_name_is_refused() -> None:
    entry = fixture.KCP.entry_function()
    values = [value for value in ir_core.collect_exprs(entry.body) if isinstance(value, expr.Call)]
    changed = invalid_vjp(saved="hm_all")
    original = changed.entry_function()
    renamed = replace(values[0], metadata=(expr.BindingMetadata(name="hm_all"),))
    region = replace(original.body, body=replace(original.body.body, args=(*original.body.body.args, renamed)))
    original = replace(original, body=region)
    with pytest.raises(ValueError, match="names an ambiguous forward value"):
        differentiate.differentiate(replace_function(changed, original), wrt=("x",))


def test_raw_backward_name_collision_is_refused() -> None:
    helper = replace(fixture.KCP.lookup("vjp"), name="backward")
    vjp = replace(fixture.KCP.lookup("vjp"), body=expr.Call(ir_core.FunctionRef((), "backward"), fixture.KCP.lookup("vjp").body.args, type=fixture.KCP.lookup("vjp").body.type))
    module = replace(fixture.KCP, functions=(fixture.KCP.entry_function(), helper, vjp))
    with pytest.raises(ValueError, match="named 'backward'"):
        differentiate.differentiate(module, wrt=("x",))


def test_implicit_self_entry_call_is_refused() -> None:
    source = fixture.KCP
    vjp = source.lookup("vjp")
    body = vjp.body
    changed = replace(body, body=expr.Call(ir_core.FunctionRef(), body.args, type=body.type), type=body.type)
    module = replace_function(source, replace(vjp, body=changed))
    with pytest.raises(ValueError, match="self-entry|recursive|recursion"):
        differentiate.differentiate(module, wrt=("x",))


def test_zero_trip_caller_loop_passes_initial_gradient() -> None:
    source = fixture.ThreeCall
    entry = source.entry_function()
    loop = next(value for value in ir_core.collect_exprs(entry.body) if isinstance(value, ir_core.LoopRegion))
    changed = replace(entry.body, body=replace(loop, extent=0))
    source = replace_function(source, replace(entry, body=changed))
    forward, backward = differentiate.differentiate(source, wrt=("x", "scale"))
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(X), fixture.split_input(X + 1))
    gradients = evaluator.evaluate(loaded(backward), fixture.split_input(DO), produced[-1])
    assert_exact(gradients[0], DO)
    torch.testing.assert_close(gradients[1], torch.zeros_like(X), rtol=0, atol=0)


def test_shifted_nonunit_caller_loop_saves_matching_rows() -> None:
    entry = fixture.ThreeCall.entry_function()
    loop = next(node for node in ir_core.collect_exprs(entry.body) if isinstance(node, ir_core.LoopRegion))
    loop = replace(loop, start=1, extent=7, step=2)
    entry = replace(entry, body=replace(entry.body, body=loop))
    module = replace_function(fixture.ThreeCall, entry)
    forward, backward = differentiate.differentiate(module, wrt=("x", "scale"))
    generator = torch.Generator().manual_seed(23)
    x = torch.rand((2,), generator=generator) + 0.25
    scale = torch.rand((2,), generator=generator) + 0.5
    cotangent = torch.rand((2,), generator=generator) + 0.125
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(x), fixture.split_input(scale))
    gradients = evaluator.evaluate(loaded(backward), fixture.split_input(cotangent), produced[-1])
    for actual, wanted in zip(gradients, three_call_gradients(x, scale, cotangent), strict=True):
        torch.testing.assert_close(global_tensor(actual), wanted, rtol=1e-6, atol=1e-6)
    rows = [row for row in differentiate.saved_values(forward) if row.type.shape[:1] == (3,)]
    assert rows
    assert all(shard_attrs(row.type) in ((), (types.Split(1),)) for row in rows)
    for position, row in enumerate(differentiate.saved_values(forward)):
        if row not in rows or not isinstance(produced[-1][position], core.ShardTensor):
            continue
        for _, local in produced[-1][position].tensor:
            assert local.shape == (3, 1)


def test_raw_tuple_helper_returns_both_gradients() -> None:
    tensor_type = fixture.GroupedKCP.entry_function().params[0].type
    dy, x, scale = (expr.Var(name=name, type=tensor_type) for name in ("dy", "x", "scale"))
    hy, hx, hs = (expr.Var(name=name, type=tensor_type) for name in ("hy", "hx", "hs"))
    pair_type = types.TupleType((tensor_type, tensor_type))
    helper = function(
        "pair_grad", (hy, hx, hs),
        expr.Tuple((autodiff.build("mul", hy, hs), autodiff.build("mul", hy, hx)), type=pair_type),
        pair_type,
    )
    body = expr.Call(ir_core.FunctionRef((), "pair_grad"), (dy, x, scale), type=pair_type)
    vjp = function("vjp", (dy, x, scale), body, pair_type)
    entry = function("forward", (x, scale), autodiff.build("mul", x, scale), tensor_type)
    module = checked_module(replace(
        fixture.TwoInputKCP, name="RawTuple", functions=(helper, entry, vjp)
    ))
    forward, backward = differentiate.differentiate(module, wrt=("x", "scale"))
    produced = evaluator.evaluate(loaded(forward), X, X + 1)
    gradients = evaluator.evaluate(loaded(backward), DO, produced[-1])
    expected = (DO * (X + 1), DO * X)
    for actual, wanted in zip(gradients, expected, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    text = inspection.as_script((forward, backward))
    restored = reload(text, backward.name)
    restored_gradients = evaluator.evaluate(loaded(restored), DO, produced[-1])
    for actual, wanted in zip(restored_gradients, expected, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_child_without_saved_parameters_keeps_grouped_saved_tuple() -> None:
    forward, backward = differentiate.differentiate(fixture.GroupedLayer, wrt=("x",))
    rows = differentiate.saved_values(forward)
    assert len(rows) == 1
    assert rows[0].origin.startswith("mul")
    child_saved = differentiate.saved_values(forward.children["kcp"])
    assert len(child_saved) == 1 and child_saved[0].parameter
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(2 * (2 * (trained * 1.25)), trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_two_trainable_inputs_have_independent_positional_gradients() -> None:
    forward, backward = differentiate.differentiate(fixture.TwoInputKCP, wrt=("x", "scale"))
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(X), fixture.split_input(X + 1))
    gradients = evaluator.evaluate(loaded(backward), fixture.split_input(DO), produced[-1])
    trained_x = X.clone().requires_grad_(True)
    trained_scale = (X + 1).clone().requires_grad_(True)
    expected = torch.autograd.grad(trained_x * trained_scale, (trained_x, trained_scale), DO)
    assert_exact(gradients[0], expected[0])
    assert_exact(gradients[1], expected[1])


def test_root_wrt_order_and_nested_tuple_gradient() -> None:
    forward, backward = differentiate.differentiate(fixture.PairKCP, wrt=("scale", "x"))
    assert [param.name for param in backward.entry_function().params] == ["dy", "saved"]
    assert backward.entry_function().return_type == types.TupleType(
        (fixture.KCP.entry_function().return_type,) * 2
    )
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(X), fixture.split_input(X + 1))
    gradients = evaluator.evaluate(loaded(backward), fixture.split_input(DO), produced[-1])
    y, hm_all = fixture.forward_math(X)
    trained_scale = (X + 1).requires_grad_(True)
    expected = torch.autograd.grad(y * trained_scale, trained_scale, DO)[0]
    assert_exact(gradients[0], expected)
    assert_exact(gradients[1], fixture.autograd_kcp(X, DO * (X + 1)))

    forward, backward = differentiate.differentiate(fixture.TupleKCP, wrt=("pair",))
    pair = (fixture.split_input(X), (fixture.split_input(X + 1),))
    result_type = fixture.TupleKCP.entry_function().return_type
    produced = evaluator.evaluate(loaded(forward), pair)
    cotangent = fixture.split_view(result_type, DO)
    gradient = evaluator.evaluate(loaded(backward), cotangent, produced[-1])
    assert isinstance(gradient[0], core.ShardTensor)
    assert isinstance(gradient[1], tuple) and len(gradient[1]) == 1
    a = X.clone().requires_grad_(True)
    b = (X + 1).clone().requires_grad_(True)
    expected = torch.autograd.grad(a**2 + b**2, (a, b), DO)
    for actual, wanted in zip((gradient[0], gradient[1][0]), expected, strict=True):
        assert_exact(actual, wanted)
    assert len(differentiate.saved_values(forward)) == 1


def test_saved_argument_is_checked_for_each_raw_formal() -> None:
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(fixture.RepeatedFormalMesh, wrt=("x",))


def partial_source() -> ir_core.Module:
    source = fixture.PartialKCP
    entry = source.entry_function()
    vjp = source.lookup("vjp")
    layout = types.ShardLayout.from_logical(
        entry.return_type.shape, entry.body.mesh, (types.Partial("sum"),),
        storage=entry.return_type.storage, owners=None,
    )
    vjp = replace(vjp, return_type=replace(entry.return_type, layout=layout))
    vjp = replace(vjp, body=replace(
        vjp.body,
        body=expr.Call(
            type=vjp.return_type,
            target=expr.op_registry.lookup("tf", (), "bitcast").builder(layout=layout),
            args=(vjp.body.body,),
        ),
        type=vjp.return_type,
    ))
    return replace(source, functions=(entry, vjp))


def test_raw_identity_result_does_not_hide_sibling_use() -> None:
    source = fixture.RepeatedFormalMesh
    saved = next(param for param in source.lookup("vjp").params if param.name == "a")
    identity = function("identity", (saved,), saved, saved.type)
    vjp = source.lookup("vjp")
    call = vjp.body
    passed = expr.Call(ir_core.FunctionRef((), "identity"), (saved,), type=saved.type)
    vjp = replace(vjp, body=replace(call, args=(call.args[0], passed, call.args[2])))
    source = checked_module(replace(source, functions=(source.entry_function(), identity, source.lookup("use_saved"), vjp)))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_transitive_raw_identity_result_does_not_hide_sibling_use() -> None:
    source = fixture.RepeatedFormalMesh
    saved = source.lookup("vjp").params[1]
    identity_arg, relay_arg = replace(saved, name="z"), replace(saved, name="relay_arg")
    identity = function("identity", (identity_arg,), identity_arg, saved.type)
    relay = function(
        "relay", (relay_arg,),
        expr.Call(ir_core.FunctionRef((), "identity"), (relay_arg,), type=saved.type), saved.type,
    )
    vjp = source.lookup("vjp")
    call = vjp.body
    passed = expr.Call(ir_core.FunctionRef((), "relay"), (saved,), type=saved.type)
    vjp = replace(vjp, body=replace(call, args=(call.args[0], passed, call.args[2])))
    source = checked_module(replace(
        source,
        functions=(source.entry_function(), identity, relay, source.lookup("use_saved"), vjp),
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_raw_identity_inside_op_operands_does_not_hide_sibling_use() -> None:
    source = fixture.RepeatedFormalMesh
    saved = source.lookup("vjp").params[1]
    identity_arg = replace(saved, name="identity_arg")
    identity = function("identity", (identity_arg,), identity_arg, saved.type)
    use = source.lookup("use_saved")
    region = use.body
    passed = expr.Call(
        ir_core.FunctionRef((), "identity"), (region.body.args[1],), type=saved.type,
    )
    use = replace(use, body=replace(region, body=autodiff.build("mul", region.body.args[0], passed)))
    source = checked_module(replace(
        source, functions=(source.entry_function(), identity, use, source.lookup("vjp")),
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_broadcast_saved_value_reaches_narrower_gpu_and_cta_scope() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    gpu = Mesh((types.Topology("gpu", 2),), (2,), names=("cp",))
    cta = Mesh((types.Topology("cta", 1),), (1,), names=("block",))
    x, dy, saved, local = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "a", "local"))
    region = ir_core.MeshRegion(
        mesh=gpu, args=(x,), params=(local,), body=autodiff.build("exp", local),
        type=tensor_type, metadata=(expr.BindingMetadata(name="a"),),
    )
    forward = function("forward", (x,), region, tensor_type)
    di, si, ci, ai = (expr.Var(name=name, type=tensor_type) for name in ("di", "si", "ci", "ai"))
    vjp = function(
        "vjp", (dy, saved),
        ir_core.MeshRegion(mesh=gpu[0], args=(dy, saved), params=(di, si), body=ir_core.MeshRegion(
            mesh=cta, args=(di, si), params=(ci, ai), body=autodiff.build("mul", ci, ai), type=tensor_type,
        ), type=tensor_type),
        tensor_type,
    )
    source = checked_module(replace(fixture.PartialKCP, name="NarrowBroadcast", functions=(forward, vjp)))
    forward, backward = differentiate.differentiate(source, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    torch.testing.assert_close(gradient, DO * X.exp(), rtol=0, atol=0)


def test_plain_saved_value_requires_a_proven_gpu_owner() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    gpu = Mesh((types.Topology("gpu", 2),), (2,), names=("cp",))
    cta = Mesh((types.Topology("cta", 1),), (1,), names=("block",))
    x, dy, saved, local = (expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "a", "local"))
    region = ir_core.MeshRegion(
        mesh=gpu[0], args=(x,), params=(local,), body=autodiff.build("exp", local),
        type=tensor_type, metadata=(expr.BindingMetadata(name="a"),),
    )
    forward = function("forward", (x,), region, tensor_type)
    di, ai = (expr.Var(name=name, type=tensor_type) for name in ("di", "ai"))
    vjp = function(
        "vjp", (dy, saved),
        ir_core.MeshRegion(
            mesh=cta, args=(dy, saved), params=(di, ai),
            body=autodiff.build("mul", di, ai), type=tensor_type,
        ),
        tensor_type,
    )
    source = checked_module(replace(
        fixture.PartialKCP, name="UnboundCTA", functions=(forward, vjp),
        topologies=(types.Topology("gpu", 2), types.Topology("cta", 1)),
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_nested_saved_scope_cannot_be_read_without_its_gpu_parent() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    gpu = Mesh((types.Topology("gpu", 2),), (2,), names=("cp",))
    cta = Mesh((types.Topology("cta", 1),), (1,), names=("block",))
    x, dy, saved, outer, inner = (
        expr.Var(name=name, type=tensor_type) for name in ("x", "dy", "a", "outer", "inner")
    )
    region = ir_core.MeshRegion(
        mesh=gpu[0], args=(x,), params=(outer,), body=ir_core.MeshRegion(
            mesh=cta, args=(outer,), params=(inner,), body=autodiff.build("exp", inner),
            type=tensor_type, metadata=(expr.BindingMetadata(name="a"),),
        ), type=tensor_type,
    )
    forward = function("forward", (x,), region, tensor_type)
    di, ai = (expr.Var(name=name, type=tensor_type) for name in ("di", "ai"))
    vjp = function(
        "vjp", (dy, saved), ir_core.MeshRegion(
            mesh=cta, args=(dy, saved), params=(di, ai),
            body=autodiff.build("mul", di, ai), type=tensor_type,
        ), tensor_type,
    )
    source = checked_module(replace(
        fixture.PartialKCP, name="NestedUnboundCTA", functions=(forward, vjp),
        topologies=(types.Topology("gpu", 2), types.Topology("cta", 1)),
    ))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_pass_through_region_result_does_not_hide_sibling_use() -> None:
    source = fixture.RepeatedFormalMesh
    saved = source.lookup("vjp").params[1]
    inner = replace(saved, name="inner")
    relay = ir_core.MeshRegion(
        mesh=source.entry_function().body.mesh, args=(saved,), params=(inner,),
        body=inner, type=saved.type,
    )
    vjp = source.lookup("vjp")
    call = vjp.body
    vjp = replace(vjp, body=replace(call, args=(call.args[0], relay, call.args[2])))
    source = checked_module(replace_function(source, vjp))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_tuple_region_projection_does_not_hide_sibling_use() -> None:
    source = fixture.RepeatedFormalMesh
    do, saved = source.lookup("vjp").params
    d, pair = replace(do, name="d"), replace(saved, name="p")
    relay = ir_core.MeshRegion(
        mesh=source.entry_function().body.mesh, args=(do, saved), params=(d, pair),
        body=expr.Tuple(
            elements=(d, pair), type=types.TupleType((do.type, saved.type)),
        ),
        type=types.TupleType((do.type, saved.type)),
    )
    projected = tensor.get_item(relay, 1, saved.type)
    vjp = source.lookup("vjp")
    call = vjp.body
    vjp = replace(vjp, body=replace(call, args=(call.args[0], projected, call.args[2])))
    source = checked_module(replace_function(source, vjp))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_raw_identity_and_raw_tuple_projection_preserve_ownership() -> None:
    source = fixture.RepeatedFormalMesh
    do, saved = source.lookup("vjp").params
    d, pair = replace(do, name="d"), replace(saved, name="p")
    relay = ir_core.MeshRegion(
        mesh=source.entry_function().body.mesh, args=(do, saved), params=(d, pair),
        body=expr.Tuple(elements=(d, pair), type=types.TupleType((do.type, saved.type))),
        type=types.TupleType((do.type, saved.type)),
    )
    for extra in ((), (autodiff.scalar(0, expr.DType.i64),)):
        extra_params = tuple(expr.Var(name=f"extra_{idx}", type=item.type) for idx, item in enumerate(extra))
        identity_params = (expr.Var(name="pair", type=relay.type), *extra_params)
        identity = function("keep", identity_params, identity_params[0], relay.type)
        passed = expr.Call(
            ir_core.FunctionRef((), "keep"), (relay, *extra), type=relay.type,
        )
        projected = tensor.get_item(passed, 1, saved.type)
        vjp = source.lookup("vjp")
        call = vjp.body
        vjp = replace(vjp, body=replace(call, args=(call.args[0], projected, call.args[2])))
        source = checked_module(replace(source, functions=(
            source.entry_function(), identity, source.lookup("use_saved"), vjp,
        )))
        with pytest.raises(ValueError, match="disjoint or sibling meshes"):
            differentiate.differentiate(source, wrt=("x",))

    pair_arg = expr.Var(name="pair_arg", type=relay.type)
    pair_type = types.TupleType((relay.type, relay.type))
    pair_return = expr.Tuple(elements=(pair_arg, pair_arg), type=pair_type)
    identity = function("pair", (pair_arg,), pair_return, pair_type)
    passed = expr.Call(ir_core.FunctionRef((), "pair"), (relay,), type=pair_type)
    projected = tensor.get_item(tensor.get_item(passed, 1, relay.type), 1, saved.type)
    vjp = source.lookup("vjp")
    call = vjp.body
    vjp = replace(vjp, body=replace(call, args=(call.args[0], projected, call.args[2])))
    source = checked_module(replace(source, functions=(
        source.entry_function(), identity, source.lookup("use_saved"), vjp,
    )))
    with pytest.raises(ValueError, match="disjoint or sibling meshes"):
        differentiate.differentiate(source, wrt=("x",))


def test_raw_relay_aligns_an_omitted_child_constant() -> None:
    source = fixture.RepeatedFormalMesh
    tensor_type = source.entry_function().params[0].type
    gpu = Mesh((types.Topology("gpu", 2),), (2,), names=("cp",))
    weight = expr.Var(name="weight", type=tensor_type, is_const=True)
    z = expr.Var(name="z", type=tensor_type)
    child = ir_core.Module(
        name="IdentityWeight", functions=(function("apply", (weight, z), z, tensor_type),),
        entry="apply", target=source.target, topologies=source.topologies,
    )
    relay_arg = expr.Var(name="relay_arg", type=tensor_type)
    relay = function(
        "relay", (relay_arg,),
        expr.Call(ir_core.FunctionRef(("child",)), (relay_arg,), type=tensor_type), tensor_type,
    )
    dy, saved, di, ai = (expr.Var(name=name, type=tensor_type) for name in ("dy", "a", "di", "ai"))
    vjp = function(
        "vjp", (dy, saved), ir_core.MeshRegion(
            mesh=gpu[0], args=(dy, saved), params=(di, ai),
            body=autodiff.build(
                "mul", di, expr.Call(ir_core.FunctionRef((), "relay"), (ai,), type=tensor_type),
            ), type=tensor_type,
        ), tensor_type,
    )
    source = replace(
        source, functions=(source.entry_function(), relay, vjp), children={"child": child},
    )
    forward, backward = differentiate.differentiate(source, wrt=("x",))
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(
        backward.load(runtime.DictResource({"child.weight": torch.ones_like(X)})), DO, produced[-1],
    )
    torch.testing.assert_close(gradient, DO * X.exp(), rtol=0, atol=0)

    child = replace(child, functions=(function("apply", (weight, z), weight, tensor_type),))
    x = source.entry_function().params[0]
    forward = function(
        "forward", (x,),
        autodiff.build("mul", x, expr.Call(ir_core.FunctionRef(("child",)), (x,), type=tensor_type)),
        tensor_type,
    )
    dy = expr.Var(name="dy", type=tensor_type)
    requested = expr.Var(name="x", type=tensor_type)
    vjp = function(
        "vjp", (dy, requested),
        autodiff.build("mul", dy, expr.Call(
            ir_core.FunctionRef((), "relay"), (requested,), type=tensor_type,
        )),
        tensor_type,
    )
    source = checked_module(replace(source, functions=(forward, relay, vjp), children={"child": child}))
    forward, backward = differentiate.differentiate(source, wrt=("x",))
    weights = runtime.DictResource({"child.weight": torch.full_like(X, 3.0)})
    produced = evaluator.evaluate(forward.load(weights), X)
    gradient = evaluator.evaluate(backward.load(weights), DO, produced[-1])
    torch.testing.assert_close(gradient, 3.0 * DO, rtol=0, atol=0)


def test_partial_evidence_composes_outer_and_nested_raw_scopes() -> None:
    tensor_type = types.TensorType.from_shape((2,), expr.DType.f32, storage=expr.StorageKind.GMEM)
    gpu = Mesh((types.Topology("gpu", 2),), (2,), names=("cp",))
    cta = Mesh((types.Topology("cta", 1),), (1,), names=("block",))
    combined = utils.from_meshes(gpu, cta)
    x, y, z, outer, inner = (
        expr.Var(name=name, type=tensor_type) for name in ("x", "y", "z", "outer", "inner")
    )
    square = function(
        "square", (z,),
        ir_core.MeshRegion(
            mesh=cta, args=(z,), params=(inner,),
            body=autodiff.build("mul", inner, inner), type=tensor_type,
        ),
        tensor_type,
    )
    middle = function(
        "middle", (y,),
        ir_core.MeshRegion(
            mesh=gpu, args=(y,), params=(outer,),
            body=expr.Call(ir_core.FunctionRef((), "square"), (outer,), type=tensor_type),
            type=tensor_type,
        ),
        tensor_type,
    )
    forward = function(
        "forward", (x,),
        expr.Call(ir_core.FunctionRef((), "middle"), (x,), type=tensor_type), tensor_type,
    )
    do, saved, di, xi = (expr.Var(name=name, type=tensor_type) for name in ("do", "x", "di", "xi"))
    partial_layout = types.ShardLayout.from_logical(
        (2,), combined, (types.Partial("sum"), types.Broadcast()),
        storage=tensor_type.storage, owners=None,
    )
    varying_layout = types.ShardLayout.from_logical(
        (2,), combined, (types.Varying(), types.Broadcast()),
        storage=tensor_type.storage, owners=None,
    )
    body = autodiff.build("mul", di, xi)
    body = autodiff.build("bitcast", autodiff.build("bitcast", body, layout=varying_layout), layout=partial_layout)
    vjp = function(
        "vjp", (do, saved),
        ir_core.MeshRegion(
            mesh=combined, args=(do, saved), params=(di, xi), body=body,
            type=replace(tensor_type, layout=partial_layout),
        ),
        replace(tensor_type, layout=partial_layout),
    )
    source = checked_module(replace(
        fixture.PartialKCP, name="NestedRawPartial", functions=(square, middle, forward, vjp),
        topologies=(types.Topology("gpu", 2), types.Topology("cta", 1)),
    ))
    entry = source.entry_function()
    entry = replace(entry, body=replace(source.lookup("middle").body, args=(entry.params[0],)))
    source = replace_function(source, entry)
    forward, backward = differentiate.differentiate(source, wrt=("x",))
    placements = tuple(types.Placement({"gpu": unit}) for unit in range(2))
    broadcast = core.ShardTensor(tensor_type, tuple((placement, X.clone()) for placement in placements))
    produced = evaluator.evaluate(loaded(forward), broadcast)
    cotangent = core.ShardTensor(tensor_type, tuple((placement, DO.clone()) for placement in placements))
    gradient = evaluator.evaluate(loaded(backward), cotangent, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**2, trained, DO)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert len([
        call for call in collect(backward, sharding.Reshard)
        if shard_attrs(call.args[0].type) == (types.Partial("sum"), types.Broadcast())
    ]) == 1


def test_partial_evidence_reaches_a_nested_raw_helper() -> None:
    source = partial_source()
    entry = source.entry_function()
    x, y, z = (replace(param) for param in entry.params for _ in range(3))
    middle = function(
        "middle", (y,), expr.Call(ir_core.FunctionRef((), "square"), (y,), type=entry.return_type),
        entry.return_type,
    )
    square = function(
        "square", (z,), ir_core.MeshRegion(
            mesh=entry.body.mesh, args=(z,), params=entry.body.params,
            body=autodiff.build("bitcast", entry.body.body, layout=entry.body.body.type.layout),
            type=entry.return_type,
        ), entry.return_type,
    )
    forward = function(
        "forward", (x,), expr.Call(ir_core.FunctionRef((), "middle"), (x,), type=entry.return_type),
        entry.return_type,
    )
    source = checked_module(replace(source, functions=(square, middle, forward, source.lookup("vjp"))))
    forward, backward = differentiate.differentiate(source, wrt=("x",))
    placements = tuple(types.Placement({"gpu": unit}) for unit in range(2))
    input_type = source.entry_function().params[0].type
    broadcast = core.ShardTensor(input_type, tuple((placement, X.clone()) for placement in placements))
    produced = evaluator.evaluate(loaded(forward), broadcast)
    cotangent = core.ShardTensor(
        backward.entry_function().params[0].type,
        tuple((placement, DO[index].expand(2).clone()) for index, placement in enumerate(placements)),
    )
    gradient = evaluator.evaluate(loaded(backward), cotangent, produced[-1])
    trained = X.clone().requires_grad_(True)
    expected = torch.autograd.grad(trained**2, trained, DO.sum().expand_as(X))[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


def test_child_partial_sum_is_reduced_once_and_max_is_refused() -> None:
    vjp = fixture.PartialKCP.lookup("vjp")
    result = fixture.PartialKCP.entry_function().return_type
    for kind, allowed in (("sum", True), ("max", False)):
        layout = types.ShardLayout.from_logical(
            result.shape,
            fixture.PartialKCP.entry_function().body.mesh,
            (types.Partial(kind),),
            storage=result.storage,
            owners=None,
        )
        changed = replace(vjp, return_type=replace(result, layout=layout))
        if allowed:
            body = replace(
                changed.body,
                body=expr.Call(
                    type=changed.return_type,
                    target=expr.op_registry.lookup("tf", (), "bitcast").builder(layout=layout),
                    args=(changed.body.body,),
                ),
                type=changed.return_type,
            )
            changed = replace(changed, body=body)
        module = replace(
            fixture.PartialKCP,
            functions=(fixture.PartialKCP.entry_function(), changed),
        )
        if not allowed:
            with pytest.raises(ValueError, match="gradient 'x'"):
                differentiate.differentiate(module, wrt=("x",))
            continue
        forward, backward = differentiate.differentiate(module, wrt=("x",))
        reductions = [
            call for call in collect(backward, sharding.Reshard)
            if shard_attrs(call.args[0].type) == (types.Partial("sum"),)
            and shard_attrs(call.type) == ()
        ]
        assert len(reductions) == 1
        assert shard_attrs(reductions[0].args[0].type) == (types.Partial("sum"),)
        input_type = forward.entry_function().params[0].type
        placements = tuple(types.Placement({"gpu": unit}) for unit in range(2))
        broadcast = core.ShardTensor(input_type, tuple((placement, X.clone()) for placement in placements))
        produced = evaluator.evaluate(loaded(forward), broadcast)
        cotangent = core.ShardTensor(
            backward.entry_function().params[0].type,
            tuple((placement, DO[index].expand(2).clone()) for index, placement in enumerate(placements)),
        )
        gradient = evaluator.evaluate(loaded(backward), cotangent, produced[-1])
        assert isinstance(gradient, torch.Tensor)
        trained = X.clone().requires_grad_(True)
        reference = torch.autograd.grad(trained**2, trained, DO.sum().expand_as(X))[0]
        torch.testing.assert_close(gradient, reference, rtol=0, atol=0)


def test_partial_exception_uses_original_distribution_and_nested_leaf_types() -> None:
    original = fixture.PartialKCP.entry_function()
    vjp = fixture.PartialKCP.lookup("vjp")
    input_type = original.params[0].type
    partial_layout = types.ShardLayout.from_logical(
        input_type.shape,
        original.body.mesh,
        (types.Partial("sum"),),
        storage=input_type.storage,
        owners=None,
    )
    changed_input = replace(original.params[0], type=replace(input_type, layout=partial_layout))
    partial_input = replace(
        original,
        params=(changed_input,),
        body=replace(original.body, args=(changed_input,)),
    )
    changed_vjp = replace(
        vjp,
        params=(vjp.params[0], replace(vjp.params[1], type=changed_input.type)),
    )
    module = replace(fixture.PartialKCP, functions=(partial_input, changed_vjp))
    with pytest.raises(ValueError, match="gradient 'x'"):
        differentiate.differentiate(module, wrt=("x",))

    sliced = Mesh(("gpu",), layout=(1,), names=("cp",))
    wrong = types.ShardLayout.from_logical(
        input_type.shape, sliced, (types.Partial("sum"),), storage=input_type.storage, owners=None
    )
    changed = replace(vjp, return_type=replace(input_type, layout=wrong))
    module = replace(fixture.PartialKCP, functions=(original, changed))
    with pytest.raises(ValueError, match="gradient 'x'"):
        differentiate.differentiate(module, wrt=("x",))

    mesh = fixture.PartialKCP.entry_function().body.mesh
    plain = replace(
        scalar(), shape=(2,),
        layout=types.ShardLayout.from_logical(
            (2,), mesh, (types.Broadcast(),), storage=expr.StorageKind.GMEM, owners=None
        ),
    )
    pair_type = types.TupleType((plain, types.TupleType((plain,))))
    pair = expr.Var(name="pair", type=pair_type)
    first = tensor.get_item(pair, 0, plain)
    second = tensor.get_item(tensor.get_item(pair, 1, types.TupleType((plain,))), 0, plain)
    forward_params = tuple(expr.Var(name=name, type=plain) for name in ("a", "b"))
    forward_body = ir_core.MeshRegion(
        mesh=mesh, params=forward_params, args=(first, second),
        type=types.TupleType((plain, plain)),
        body=expr.Tuple(
            type=types.TupleType((plain, plain)),
            elements=tuple(
                expr.Call(type=plain, target=fixture.Summary(), args=(param,))
                for param in forward_params
            ),
        ),
    )
    forward_function = ir_core.Function.from_parts(
        name="forward", params=(pair,), body=forward_body,
        return_type=types.TupleType((plain, plain)),
    )
    do = expr.Var(name="do", type=plain)
    second_do = expr.Var(name="second_do", type=plain)
    saved = expr.Var(name="pair", type=pair_type)
    inputs = (do, second_do, saved)
    firsts = (do, tensor.get_item(saved, 0, plain))
    second_cotangent = second_do
    partial_layout = types.ShardLayout.from_logical(
        (2,), mesh, (types.Partial("sum"),), storage=plain.storage, owners=None
    )
    partial = replace(plain, layout=partial_layout)
    region_params = tuple(expr.Var(name=f"v{index}", type=plain) for index in range(4))
    first_gradient = autodiff.build(
        "mul", autodiff.scalar(2.0, plain.dtype),
        expr.Call(type=plain, target=fixture.BwdSummary(), args=(region_params[0], region_params[2])),
    )
    second_gradient = expr.Call(
        type=plain, target=fixture.BwdSummary(), args=(region_params[1], region_params[3])
    )
    second_gradient = expr.Call(
        type=partial,
        target=fixture.TransposePartial(layout=partial_layout),
        args=(second_gradient,),
    )
    second_saved = tensor.get_item(tensor.get_item(saved, 1, types.TupleType((plain,))), 0, plain)
    backward_body = ir_core.MeshRegion(
        mesh=mesh,
        params=region_params,
        args=(firsts[0], second_cotangent, firsts[1], second_saved),
        type=types.TupleType((plain, types.TupleType((partial,)))),
        body=expr.Tuple(
            type=types.TupleType((plain, types.TupleType((partial,)))),
            elements=(first_gradient, expr.Tuple(type=types.TupleType((partial,)), elements=(second_gradient,))),
        ),
    )
    vjp_function = ir_core.Function.from_parts(
        name="vjp", params=inputs, body=backward_body,
        return_type=types.TupleType((plain, types.TupleType((partial,)))),
    )
    module = ir_core.Module(
        name="NestedPartial", functions=(forward_function, vjp_function), entry="forward",
        target=fixture.PartialKCP.target, topologies=fixture.PartialKCP.topologies,
    )
    forward, backward = differentiate.differentiate(module, wrt=("pair",))
    assert len([
        call for call in ir_core.collect_exprs(backward.entry_function().body)
        if isinstance(call, expr.Call) and call.target == ir_core.FunctionRef((), "vjp")
    ]) == 1
    reductions = [
        call for call in collect(backward, sharding.Reshard)
        if shard_attrs(call.args[0].type) == (types.Partial("sum"),)
    ]
    assert len(reductions) == 1
    placements = types.Placement.from_mesh(mesh)
    first_input = core.ShardTensor(plain, tuple((p, X.clone()) for p in placements))
    second_input = core.ShardTensor(plain, tuple((p, X.clone() + 1) for p in placements))
    first_cotangent = core.ShardTensor(plain, tuple((p, DO[0].expand(2).clone()) for p in placements))
    second_cotangent = core.ShardTensor(plain, tuple((p, DO[1].expand(2).clone()) for p in placements))
    produced = evaluator.evaluate(loaded(forward), (first_input, (second_input,)))
    gradient = evaluator.evaluate(
        loaded(backward), first_cotangent, second_cotangent, produced[-1]
    )
    a, b = X.clone().requires_grad_(True), (X + 1).clone().requires_grad_(True)
    expected = torch.autograd.grad((a**2, b**2), (a, b), (DO[0].expand_as(a), DO[1].expand_as(b)))
    torch.testing.assert_close(gradient[0].to_global().tensor, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(gradient[1][0], expected[1], rtol=0, atol=0)


def test_mixed_result_types_skip_integer_cotangent_and_use_unused_float_result() -> None:
    forward, backward = differentiate.differentiate(fixture.MixedKCP, wrt=("x",))
    assert [param.name for param in backward.entry_function().params] == ["do", "unused", "saved"]
    produced = evaluator.evaluate(loaded(forward), fixture.split_input(X))
    assert len(produced) == 4
    torch.testing.assert_close(produced[1].to_global().tensor, X.to(torch.int32))
    gradient = evaluator.evaluate(
        loaded(backward), fixture.split_input(DO), fixture.split_input(DO + 1), produced[-1]
    )
    assert_exact(gradient, 2 * DO * X + 3 * (DO + 1))


def test_completed_loop_result_is_saved_outside_the_loop() -> None:
    forward, backward, y, saved, gradient = run_generated(fixture.LoopResultKCP, X, DO)
    rows = differentiate.saved_values(forward)
    assert [row.name for row in rows] == ["x", "completed", "final_all"]
    assert all(not row.origin.startswith("stack") for row in rows)
    final = X
    assert_exact(y, fixture.forward_math(final)[0])
    assert_exact(saved[1], final)
    torch.testing.assert_close(saved[2], final * final, rtol=0, atol=0)
    assert_exact(gradient, fixture.autograd_kcp(final, DO))


def test_saved_views_share_backing_storage() -> None:
    forward, backward, y, saved, gradient = run_generated(fixture.ViewKCP, X, DO)
    rows = differentiate.saved_values(forward)
    assert [row.name for row in rows] == ["left", "right"]
    assert all(row.buffer is None for row in rows)
    assert_exact(y, 2 * X**3)
    assert_exact(gradient, 6 * DO * X**2)


def test_child_const_saved_values_execute_with_loaded_resources() -> None:
    forward, backward = differentiate.differentiate(fixture.ConstLayer, wrt=("scale",))
    resource = runtime.DictResource({"kcp.x": X.clone()})
    expected = X**3
    produced = evaluator.evaluate(forward.load(resource), fixture.split_input(X + 1))
    assert_exact(produced[0], expected * (X + 1))
    gradients = evaluator.evaluate(backward.load(resource), fixture.split_input(DO), produced[-1])
    assert_exact(gradients, expected * DO)


def test_ordinary_entry_named_vjp_uses_autodiff() -> None:
    source = fixture.GroupedKCP
    entry = replace(source.entry_function(), name="vjp")
    module = replace(source, functions=(entry,), entry="vjp")
    forward, backward = differentiate.differentiate(module, wrt=("x",))
    assert [function.name for function in backward.functions] == ["backward"]
    produced = evaluator.evaluate(loaded(forward), X)
    gradient = evaluator.evaluate(loaded(backward), DO, produced[-1])
    torch.testing.assert_close(gradient, 2 * DO, rtol=0, atol=0)


def test_transpose_control_has_reduce_scatter_not_authored_backward_gather() -> None:
    forward, backward, y, saved, dx = run_generated(fixture.TransposeKCP, X, DO)
    assert_exact(y, torch.tensor([4.0, 21.0]))
    assert_exact(dx, fixture.autograd_kcp(X, DO))
    transitions = collect(backward, sharding.Reshard)
    assert any(
        shard_attrs(call.args[0].type) == (types.Partial("sum"),)
        and shard_attrs(call.type) == (types.Split(0),)
        for call in transitions
    )
    assert not collect(backward, fixture.BwdSummary)
    assert not collect(backward, fixture.BwdRecur)
