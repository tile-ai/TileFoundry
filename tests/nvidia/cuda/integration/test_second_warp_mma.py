"""An MMA issued by the second of two warps, finalized for an sm_89 card.

Its accumulator lies on a slice of a mesh that names the cta and the thread topology. See
[runtime §2.3.2](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#232-layoutmeshcuh).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import analysis, cli
from tilefoundry.schedule import finalize

FIXTURE = Path(__file__).parents[1] / "fixtures" / "integration" / "second_warp_mma.py"


@pytest.mark.sm89
def test_the_second_warp_of_two_matches_on_the_card():
    """Integer-valued bf16 operands keep every partial sum exact."""
    module = cli.load_authored_ir(f"{FIXTURE}:SecondWarpMma")
    checked = analysis.check_program(module, module.entry_function())
    compiled = tilefoundry.build(finalize(analysis.analyze(*checked, analysis=("memory", "sync"))))
    lhs, rhs = module.entry_function().params
    (m, k), (_, n) = lhs.type.shape, rhs.type.shape
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-4, 5, (m, k), generator=generator).to(torch.bfloat16)
    b = torch.randint(-4, 5, (k, n), generator=generator).to(torch.bfloat16)
    result = torch.full((m, n), float("nan"), device="cuda")
    compiled(a.cuda(), b.cuda(), result)
    torch.cuda.synchronize()
    assert torch.equal(result.cpu(), a.float() @ b.float())
