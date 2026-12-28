"""Finalization requires sync analysis on targets that lower asynchronous operations."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tilefoundry import analysis, cli
from tilefoundry.ir import tir
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize


def test_finalization_requires_sync_analysis():
    path = Path(__file__).parents[1] / "schedule/sm89_e4m3_gemm.py"
    module = cli.load_authored_ir(f"{path}:SM89_E4M3_GEMM")
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory",))
    with pytest.raises(transforms.LoweringError, match="needs the result of analyze"):
        finalize(result)


@pytest.mark.parametrize(
    ("owner", "name", "value", "message"),
    [
        ("tilefoundry.ir.utils", "within_mesh_scope", lambda mesh, scope: False, "is issued on a mesh not within its scope's"),
        ("tilefoundry.ir.tir.sync", "classify", lambda mesh: tir.sync.SyncBarrier.GRID, "a scope that no thread mesh binds"),
        ("tilefoundry_nvidia.cuda.analysis.sync", "LOOP_LIMIT", 1, "did not settle within its limit"),
    ],
    ids=["an issuing mesh outside its scope", "a barrier no thread mesh holds", "a loop that does not settle"],
)
def test_the_family_refuses_what_it_cannot_order(owner, name, value, message):
    path = Path(__file__).parents[1] / "schedule/sm89_e4m3_gemm.py"
    module = cli.load_authored_ir(f"{path}:SM89_E4M3_GEMM")
    with patch(f"{owner}.{name}", value), pytest.raises(analysis.Error, match=message):
        analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory", "sync"))


def test_fill_requires_one_writer():
    path = Path(__file__).parents[1] / "schedule/mesh_zeros_submesh.py"
    module = cli.load_authored_ir(str(path))
    with patch("tilefoundry.passes.transforms.convert_hir_to_tir.first_thread", lambda enclosing, topologies: None):
        with pytest.raises(analysis.Error, match="two threads that execute Fill tensor write one shared"):
            analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis=("memory", "sync"))
