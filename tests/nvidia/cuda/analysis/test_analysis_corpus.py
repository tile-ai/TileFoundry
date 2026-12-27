"""Two FSDP training steps against Torch SGD momentum (D6)."""

from pathlib import Path

import pytest
import torch

from tilefoundry import analysis, cli
from tilefoundry.interfaces import evaluator

PROGRAM = Path(__file__).with_name("fsdp_mlp.py")


@pytest.mark.parametrize("name", ("release_step", "retain_step"))
def test_training_matches_torch(name):
    module = cli.load_authored_ir(f"{PROGRAM}:Training.{name}")
    result = analysis.analyze(
        *analysis.check_program(module, module.entry_function()),
        analysis=("compute-cost", "memory", "roofline", "performance"),
    )
    participants = cli.load_namespace(str(PROGRAM))[0]["participants"]
    generator = torch.Generator().manual_seed(183)
    w1 = torch.nn.Parameter(torch.randn(8, 8, generator=generator) / 4)
    w2 = torch.nn.Parameter(torch.randn(8, 4, generator=generator) / 4)
    optimizer = torch.optim.SGD((w1, w2), lr=0.01, momentum=0.9)
    held = (w1.detach().clone(), w2.detach().clone(), torch.zeros_like(w1), torch.zeros_like(w2))
    context = evaluator.EvaluateContext(module=result.module)
    for step in range(2):
        x = (torch.randn(8, 8, generator=generator) / 4 + step / 10).requires_grad_()
        tgt = torch.randn(8, 4, generator=generator) / 4
        optimizer.zero_grad()
        expected_y = torch.relu(x @ w1) @ w2
        loss = torch.nn.functional.mse_loss(expected_y, tgt)
        loss.backward()
        expected = (expected_y.detach(), loss.detach(), x.grad, w1.grad.clone(), w2.grad.clone())
        before = tuple(item.clone() for item in held)
        actual = evaluator.evaluate(result.function, x.detach(), tgt, *held, context=context)
        for item, saved in zip(held, before, strict=True):
            assert torch.equal(item, saved), f"step {step}: an input was written"
        normalized = (*actual[:2], actual[2] / participants, *actual[3:5])
        for index, (item, reference) in enumerate(zip(normalized, expected, strict=True)):
            torch.testing.assert_close(
                item, reference, rtol=1e-5, atol=1e-6, msg=lambda m: f"step {step}, output {index}: {m}"
            )
        optimizer.step()
        momentum = tuple(optimizer.state[w]["momentum_buffer"] for w in (w1, w2))
        held = actual[5:]
        for index, (item, reference) in enumerate(zip(held, (w1, w2, *momentum), strict=True)):
            torch.testing.assert_close(
                item, reference, rtol=1e-5, atol=1e-6, msg=lambda m: f"step {step}, state {index}: {m}"
            )
