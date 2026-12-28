"""AMX evaluation from the installed wheel: the C sources are shipped, build and load."""

import shutil

from tests.core.installed.conftest import REPO, _run

CHAINS = REPO / "tests/apple/amx/ir/instruction_chains.py"
RUN_CHAINS = """\
import sys

import torch

from tilefoundry import cli
from tilefoundry.interfaces import evaluator

ramp = torch.arange(16, dtype=torch.float32).reshape(1, 16)
cases = {
    "Axpy": (ramp, torch.full_like(ramp, 2), torch.full_like(ramp, 100)),
    "Interleaved": (ramp,),
    "Narrow": (torch.arange(32, dtype=torch.float32).reshape(1, 32) - 16,),
    "Widen": (
        torch.arange(1024, dtype=torch.float32).reshape(32, 32),
        torch.arange(32, dtype=torch.float16).reshape(32, 1) - 7,
        torch.arange(32, dtype=torch.float16).reshape(1, 32) + 3,
    ),
}
for name, args in cases.items():
    program = cli.load_authored_ir(f"{sys.argv[1]}:{name}")
    reference = cli.load_authored_ir(f"{sys.argv[1]}:{name}Reference")
    expected = evaluator.evaluate(reference, *args)
    actual = evaluator.evaluate(program, *args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
print(len(cases))
"""

def test_importing_the_target_builds_nothing(installation, outside, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path))
    done = _run([installation / "bin" / "python", "-c", "import tilefoundry_apple.amx"], outside)
    assert done.returncode == 0, done.stderr
    assert not any(tmp_path.iterdir())


def test_instruction_chains_evaluate_from_the_wheel(installation, outside, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path))
    shutil.copy(CHAINS, outside / CHAINS.name)
    done = _run([installation / "bin" / "python", "-c", RUN_CHAINS, CHAINS.name], outside)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "4", done.stdout
    (build,) = tmp_path.iterdir()
    assert str(installation) in (build / "build.ninja").read_text()
