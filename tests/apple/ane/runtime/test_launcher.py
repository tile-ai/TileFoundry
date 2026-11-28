"""The launcher's copies between host tensors and surfaces, compiled with it and run on CPU."""

import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest
import tvm_ffi

UNAVAILABLE = 77


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("clang++") is None,
    reason="the launcher builds with clang++ on macOS",
)
def test_transfer_paths(tmp_path):
    """Row, single and element copies give the same surface bytes and the same host values.

    The layouts are rows of 16 padded to 32 elements (a copy per row), rows of 128 that fill
    256 bytes (one copy), one element per padded row, and a [32, 16] matrix held as the map
    [1, 8, 4, 16]; each is copied from a dense and from a strided host tensor and back.
    """
    library = Path(tvm_ffi.libinfo.find_libtvm_ffi())
    binary = tmp_path / "transfer"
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
    result = subprocess.run([str(binary)], capture_output=True, text=True)
    if result.returncode == UNAVAILABLE:
        pytest.skip("AppleNeuralEngine.framework does not load on this host")
    assert result.returncode == 0, result.stdout
