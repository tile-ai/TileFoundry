"""AMX evaluation from the installed wheel: the C sources are shipped, build and load."""

import shutil

from tests.core.installed.conftest import REPO, _run

CHAINS = REPO / "tests/apple/amx/ir/test_instruction_chains.py"
RUN_CHAINS = """\
import sys
from importlib import import_module

module = import_module(sys.argv[1])
tests = [test for name, test in vars(module).items() if name.startswith("test_") and callable(test)]
for test in tests:
    test()
print(len(tests))
"""


def test_importing_the_target_builds_nothing(installation, outside, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path))
    done = _run([installation / "bin" / "python", "-c", "import tilefoundry_apple.amx"], outside)
    assert done.returncode == 0, done.stderr
    assert not any(tmp_path.iterdir())


def test_instruction_chains_evaluate_from_the_wheel(installation, outside, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path))
    shutil.copy(CHAINS, outside / CHAINS.name)
    done = _run([installation / "bin" / "python", "-c", RUN_CHAINS, CHAINS.stem], outside)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "4", done.stdout
    (build,) = tmp_path.iterdir()
    assert str(installation) in (build / "build.ninja").read_text()
