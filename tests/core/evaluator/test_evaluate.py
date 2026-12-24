"""Core scalar, call, and loop evaluation semantics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.core._corpus import Case, case, check_case, special
from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core, expr
from tilefoundry.target import cpu

CORE = Path(__file__).parents[1] / "fixtures" / "evaluator" / "core_semantics.py"


class CoreEvalCase(Case):
    """A core-semantics program evaluated against its torch reference."""


@case
class PythonScalarConstantOperand(CoreEvalCase):
    path: Path = CORE
    name: str | None = "AddScalar"

    def guard(self, state, problems):
        add_scalar = state.entry_function()
        x = torch.randn(4)
        assert torch.allclose(evaluator.evaluate(add_scalar, x), x + 2.0)


@case
class CallBindsCalleeParams(CoreEvalCase):
    path: Path = CORE
    name: str | None = "CallerCallee"

    def guard(self, state, problems):
        caller = state.entry_function()
        context = evaluator.EvaluateContext(module=state)
        a, b = torch.randn(4), torch.randn(4)
        assert torch.allclose(evaluator.evaluate(caller, a, b, context=context), (a + b) * b)


def test_equal_params_keep_distinct_bindings():
    tensor_type = TensorType((1,), DType.f32, layout=None, storage="gmem")
    first = expr.Var(name="same", type=tensor_type)
    second = expr.Var(name="same", type=tensor_type)
    function = core.Function.from_parts(
        name="same_named_params",
        params=(first, second),
        body=first,
        return_type=tensor_type,
    )

    result = evaluator.evaluate(function, torch.tensor([1.0]), torch.tensor([2.0]))

    assert torch.equal(result, torch.tensor([1.0]))


@module(entry="run")
class WeightLeaf:
    @func
    def run(x: Tensor[(1,), "f32"], w: ConstTensor[(1,), "f32"]):
        return x * w


@module(entry="run")
class WeightBranch:
    leaf = WeightLeaf

    @func
    def run(x: Tensor[(1,), "f32"]):
        return leaf(x)


@module(entry="run", target=cpu.Target())
class WeightRoot:
    branch = WeightBranch

    @func
    def run(x: Tensor[(1,), "f32"], w: ConstTensor[(1,), "f32"]):
        return branch(x * w)


def test_weight_release_options_reach_nested_calls(tmp_path, monkeypatch) -> None:
    """Both the entry and a grandchild obey the active release policy."""
    weights = {"w": torch.tensor([2.0]), "branch.leaf.w": torch.tensor([3.0])}
    save_file(weights, str(tmp_path / "model.safetensors"))
    store = runtime.SafetensorsResource(str(tmp_path), device="cpu")
    reading = WeightRoot.load(store)
    reads, releases = Counter(), Counter()
    read_one = runtime.SafetensorsResource.read_one
    release = runtime.SafetensorsResource.release

    def count_read(resource, name):
        reads[name] += 1
        return read_one(resource, name)

    def count_release(resource, name):
        releases[resource.prefix + name] += 1
        release(resource, name)

    monkeypatch.setattr(runtime.SafetensorsResource, "read_one", count_read)
    monkeypatch.setattr(runtime.SafetensorsResource, "release", count_release)
    x, expected = torch.ones(1), torch.tensor([6.0])

    def counts(read_count, release_count):
        assert reads == dict.fromkeys(weights, read_count)
        assert releases == dict.fromkeys(weights, release_count)

    assert torch.equal(reading(x), expected)
    assert torch.equal(reading(x), expected)
    counts(2, 2)

    with evaluator.Scope(resource="resident"):
        assert torch.equal(reading(x), expected)
        assert torch.equal(reading(x), expected)
        counts(3, 2)

        stream = evaluator.Options(resource="stream")
        assert torch.equal(evaluator.evaluate(reading, x, options=stream), expected)
        counts(3, 3)

        with pytest.raises(RuntimeError, match="leave scope"), evaluator.Scope(resource="stream"):
            assert torch.equal(reading(x), expected)
            counts(4, 4)
            raise RuntimeError("leave scope")

        with evaluator.Scope():
            assert torch.equal(reading(x), expected)
            assert torch.equal(reading(x), expected)
        counts(5, 4)

    assert torch.equal(reading(x), expected)
    counts(5, 5)

    bad = runtime.SafetensorsResource(
        str(tmp_path), device="cpu", alias={"w": runtime.Preprocessed("w", lambda tensor: tensor[:0])},
    )
    with pytest.raises(ValueError, match="weight 'w' has shape"):
        WeightRoot.load(bad)(x)
    assert not bad.read_tensors

    drawn = WeightRoot.load(runtime.DrawnResource(WeightRoot, torch.Generator().manual_seed(3), "cpu"))
    assert torch.equal(drawn(x), drawn(x))

    for configure in (evaluator.Options, evaluator.Scope):
        with pytest.raises(ValueError, match="'stream' or 'resident'"):
            configure(resource="invalid")
        with pytest.raises(TypeError, match="unexpected keyword argument 'unknown'"):
            configure(unknown=True)


@case
class SingleCarryAccumulator(CoreEvalCase):
    """Carry init comes from the IR's args (the param ``a``), looped 3×."""

    path: Path = CORE
    name: str | None = "CarrySum"

    def guard(self, state, problems):
        carry_sum = state.entry_function()
        a, b = torch.randn(4), torch.randn(4)
        assert torch.allclose(evaluator.evaluate(carry_sum, a, b), a + 3 * b)


@case
class MultiCarryAccumulator(CoreEvalCase):
    """Two carries projected through TupleGetItem (a TupleValue)."""

    path: Path = CORE
    name: str | None = "CarryTwo"

    def guard(self, state, problems):
        carry_two = state.entry_function()
        a, b = torch.randn(4), torch.randn(4)
        out = evaluator.evaluate(carry_two, a, b)
        assert torch.allclose(out, (a + 2 * b) + (b + 2 * a))


CASES = special(CoreEvalCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_core_eval_case(case: CoreEvalCase) -> None:
    check_case(case)
