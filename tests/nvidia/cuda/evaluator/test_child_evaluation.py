"""Evaluator core mechanics.

Evaluator core mechanics: function-call binding, SSA identity, loop carry and
scalar-constant materialization.

Op-level value oracles live in the model References, which run whole decoders
through this same walker; what a real model's shape cannot make visible is kept
here on small parsed programs -- two params that are structurally equal, and a
carry whose init comes from the IR rather than from a first iteration.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from examples.fsdp_training.reference import check_training
from tilefoundry import analysis, cli
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core

_DEV = "cpu"
SCALED_MODULES = Path(__file__).parents[1] / "parser" / "Inputs" / "scaled_modules.py"
EVALUATOR = Path(__file__).parents[1] / "Inputs" / "evaluator"


class _Weights:
    """A resource whose subtree is the dotted prefix, like a checkpoint's."""

    def __init__(self, values: dict) -> None:
        self.values = values

    def load(self, name: str):
        return self.values[name]

    def release(self, name: str) -> None:
        return None

    def subtree(self, name: str) -> "_Weights":
        prefix = f"{name}."
        return _Weights(
            {k[len(prefix) :]: v for k, v in self.values.items() if k.startswith(prefix)}
        )


def test_runs_against_the_child_reading() -> None:
    state = cli.load_authored_ir(f"{SCALED_MODULES}:FusedScaledParent")
    x = torch.arange(4, dtype=torch.float32)
    w = torch.tensor([2.0, 3.0, 4.0, 5.0])
    reading = state.load(_Weights({"scaled.w": w}))

    assert torch.equal(evaluator.evaluate(reading.fused, x), x * w)



def test_two_independent_readings() -> None:
    state = cli.load_authored_ir(f"{SCALED_MODULES}:FusedScaledParent")
    x = torch.ones(4)
    first = state.load(_Weights({"scaled.w": torch.full((4,), 2.0)}))
    second = state.load(_Weights({"scaled.w": torch.full((4,), 5.0)}))

    assert torch.equal(evaluator.evaluate(second.fused, x), torch.full((4,), 5.0))
    assert torch.equal(evaluator.evaluate(first.fused, x), torch.full((4,), 2.0))



def test_two_bindings_of_one_child() -> None:
    state = cli.load_authored_ir(f"{SCALED_MODULES}:PairedScaledParent")
    x = torch.ones(4)
    reading = state.load(
        _Weights({"left.w": torch.full((4,), 2.0), "right.w": torch.full((4,), 7.0)})
    )

    assert torch.equal(evaluator.evaluate(reading.both, x), torch.full((4,), 9.0))



def test_looped_child_call() -> None:
    state = cli.load_authored_ir(f"{EVALUATOR / "looped_child_call.py"}:_Looped")
    x = torch.ones(4)
    w = torch.full((4,), 2.0)
    reading = state.load(_Weights({"scaled.w": w}))

    assert torch.equal(evaluator.evaluate(reading.looped, x), x * w * w * w)



def test_dispatch_variant_child_call() -> None:
    state = cli.load_authored_ir(f"{EVALUATOR / "dispatch_variant_child_call.py"}:_Dispatch")
    (variant,) = state.entry_function().variants
    assert variant.body.target == core.FunctionRef(("scaled",), None)
    assert len(variant.body.args) == 1
    assert [p.is_const for p in core.resolve(state, variant.body.target)[1].params] == [
        False,
        True,
    ]



@pytest.mark.parametrize("selector", ("Release1", "Retain1", "Release2", "Retain2"))
def test_fsdp_training_matches_torch(selector) -> None:
    source = EVALUATOR / "fsdp_training_example.py"
    state = cli.load_authored_ir(f"{source}:{selector}")
    module, _ = analysis.check_program(state, state.entry_function())
    errors = check_training(module)
    assert set(errors) == {"logits", "loss", "gradients", "parameters", "momentum"}
