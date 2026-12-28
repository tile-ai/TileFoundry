"""Finalization requires sync analysis on targets that lower asynchronous operations."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tilefoundry import analysis, cli
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize


def test_finalization_requires_sync_analysis():
    path = Path(__file__).parents[1] / "schedule/sm89_e4m3_gemm.py"
    module = cli.load_authored_ir(f"{path}:SM89_E4M3_GEMM")
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory",))
    with pytest.raises(transforms.LoweringError, match="needs the result of analyze"):
        finalize(result)


def test_sync_refuses_a_loop_that_does_not_settle():
    path = Path(__file__).parents[1] / "schedule/sm89_e4m3_gemm.py"
    module = cli.load_authored_ir(f"{path}:SM89_E4M3_GEMM")
    with patch("tilefoundry_nvidia.cuda.analysis.sync.LOOP_LIMIT", 1):
        with pytest.raises(analysis.Error, match="did not settle within its limit"):
            analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory", "sync"))
