"""Call signatures for weighted Modules before and after loading."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tilefoundry import cli, runtime
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core

WEIGHTED = Path(__file__).parents[1] / "Inputs/dsl/weighted_modules.py"


def test_module_runner_takes_weights():
    """A Module's callable takes every declared param, a ``ConstTensor`` one included.

    A Module's callable takes every declared param, a ``ConstTensor`` one
    included; a ``LoadedModule``'s takes activations alone. Each wrong argument
    list is refused naming the runner it wanted, and neither is sent to the
    other's.
    """
    _Weighted = cli.load_authored_ir(f"{WEIGHTED}:_Weighted")

    ones = torch.ones(2, dtype=torch.float32)
    weight = torch.full((2,), 3.0)

    assert evaluator.evaluate(_Weighted.scale, ones, weight).float().cpu().tolist() == [3.0, 3.0]

    with pytest.raises(evaluator.EvalError, match=r"expects 2 inputs, got 1"):
        evaluator.evaluate(_Weighted.scale, ones)

    loaded = _Weighted.load(runtime.DictResource({"w": weight}))
    with pytest.raises(evaluator.EvalError, match=r"expects 1 activation") as excinfo:
        evaluator.evaluate(loaded.scale, ones, weight)
    assert "load(resource)" not in str(excinfo.value)



def test_ambiguous_functions_on_a_manually_constructed_module():
    source = Path(__file__).with_name("class_body_lookup.py")
    base = cli.load_authored_ir(f"{source}:_Demo").lookup("leaf")
    dup = core.Module("Dup", (replace(base, name="dup"), replace(base, name="dup")), "dup")

    with pytest.raises(AttributeError, match="resolves to 2 entries"):
        _ = dup.dup
    with pytest.raises(ValueError, match="exactly one function, found 2"):
        dup.lookup("dup")


def test_entryless_module_reports_missing_entry_and_attribute():
    source = Path(__file__).with_name("class_body_lookup.py")
    module = cli.load_authored_ir(f"{source}:_NoStep")

    with pytest.raises(ValueError, match="declares no entry"):
        module()
    with pytest.raises(AttributeError, match="has no function, child module, or method"):
        _ = module.absent
