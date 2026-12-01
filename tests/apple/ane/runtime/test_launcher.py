"""Host-side tests for the launcher's tensor copies and external surface bindings."""

import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest
import tvm_ffi

UNAVAILABLE = 77


pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("clang++") is None,
    reason="the launcher builds with clang++ on macOS",
)
@pytest.fixture(scope="module")
def launcher_test_binary(tmp_path_factory):
    library = Path(tvm_ffi.libinfo.find_libtvm_ffi())
    binary = tmp_path_factory.mktemp("launcher") / "transfer"
    subprocess.run(
        [
            "clang++", "-std=c++17",
            f"-I{tvm_ffi.libinfo.find_include_path()}",
            f"-I{files('tilefoundry_apple.ane.codegen').joinpath('include')}",
            f"-I{files('tilefoundry_apple.ane.runtime')}",
            str(Path(__file__).with_name("transfer.cpp")), "-o", str(binary),
            "-framework", "CoreFoundation", "-framework", "IOSurface", "-framework", "Security",
            "-lobjc", str(library), f"-Wl,-rpath,{library.parent}",
        ],
        check=True,
        capture_output=True,
    )
    return binary


def run_host_test(binary, case):
    result = subprocess.run([str(binary), case], capture_output=True, text=True)
    if result.returncode == UNAVAILABLE:
        pytest.skip("AppleNeuralEngine.framework does not load on this host")
    assert result.returncode == 0, result.stdout + result.stderr


def test_transfer_paths(launcher_test_binary):
    """Round-trip dense and strided host tensors through dense and padded surfaces."""
    run_host_test(launcher_test_binary, "transfer")


def test_external_surface_binding(launcher_test_binary):
    """Check external object ownership, layout, failed binds and request isolation."""
    run_host_test(launcher_test_binary, "bind")
