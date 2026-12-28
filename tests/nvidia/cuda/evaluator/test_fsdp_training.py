"""Compare CPU FSDP training with PyTorch autograd and momentum updates."""

from pathlib import Path

import pytest

from tests.nvidia.cuda.evaluator.Inputs.fsdp_training.reference import check_training
from tilefoundry import analysis, cli

EVALUATOR = Path(__file__).parents[1] / "Inputs" / "evaluator"


@pytest.mark.parametrize("selector", ("Release1", "Retain1", "Release2", "Retain2"))
def test_fsdp_training_matches_torch(selector) -> None:
    source = EVALUATOR / "fsdp_training_example.py"
    state = cli.load_authored_ir(f"{source}:{selector}")
    module, _ = analysis.check_program(state, state.entry_function())
    errors = check_training(module)
    assert set(errors) == {"logits", "loss", "gradients", "parameters", "momentum"}
