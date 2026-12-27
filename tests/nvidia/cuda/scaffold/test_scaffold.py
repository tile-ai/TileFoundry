"""Standalone CUDA projects exercised through their authored runtime modules."""

import subprocess
from pathlib import Path

import pytest
import torch

import tilefoundry
from tilefoundry import cli

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "scaffold"

CASES = ("hir_moe", "hir_layers", "tir_launches", "tir_dispatch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fixture", CASES)
def test_scaffold_skeleton_builds_and_runs(fixture, tmp_path):
    source = f"{FIXTURES / (fixture + '.py')}:Root"
    project = tmp_path / "project"
    assert cli.main(["scaffold", source, str(project)]) == 0
    assert (project / "CMakeLists.txt").is_file()
    assert (project / "host.cpp").is_file()
    assert list(project.glob("device_*.cu"))
    assert (project / "build" / "libRoot.so").is_file()
    fresh = tmp_path / "standalone"
    subprocess.run(
        ["cmake", "-G", "Ninja", "-S", str(project), "-B", str(fresh)],
        check=True,
        text=True,
        timeout=300,
    )
    subprocess.run(
        ["cmake", "--build", str(fresh), "--parallel", "2"],
        check=True,
        text=True,
        timeout=300,
    )
    Runtime = cli.load_namespace(str(FIXTURES / f"{fixture}.py"))[0]["Runtime"]
    runtime = Runtime(fresh / "libRoot.so")
    for extent in (2, 8, 14):
        runtime(torch.randn(extent, 8, dtype=torch.float32, device="cuda"))
        torch.cuda.synchronize()


def test_nonempty_output_is_preserved(tmp_path, capsys):
    sentinel = tmp_path / "authored.cu"
    sentinel.write_text("handwritten kernel")
    assert cli.main(["scaffold", f"{FIXTURES / 'hir_moe.py'}:Root", str(tmp_path)]) == 1
    assert "must be empty" in capsys.readouterr().err
    assert sentinel.read_text() == "handwritten kernel"
    assert tuple(tmp_path.iterdir()) == (sentinel,)


def test_scaffold_needs_a_device_target(tmp_path, capsys):
    source = FIXTURES.parent / "diagnostics" / "scaffold_cpu.py"
    project = tmp_path / "project"
    assert cli.main(["scaffold", f"{source}:Root", str(project)]) == 1
    assert "expected one device Target, found 0" in capsys.readouterr().err
    assert not project.exists()


@pytest.mark.parametrize("fixture", ("hir_moe", "hir_layers"))
def test_scaffold_full_refuses_hir(fixture):
    module = cli.load_authored_ir(f"{FIXTURES / (fixture + '.py')}:Root")
    with pytest.raises(ValueError, match="finalize needs the result of analyze"):
        tilefoundry.compile(module)
