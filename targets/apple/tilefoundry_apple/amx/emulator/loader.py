"""The corsix/amx C simulator (Peter Cawley, MIT) is the AMX instruction semantics.

Importing this module builds the library the first time and loads it.
"""

import ctypes
import hashlib
import pathlib
import platform
import shutil

import tvm_ffi.cpp

from tilefoundry import utils

if shutil.which("ninja") is None:
    raise RuntimeError("AMX emulator: 'ninja' not on PATH")

HERE = pathlib.Path(__file__).parent
FILES = tuple(sorted(path for path in HERE.iterdir() if path.suffix in (".c", ".h", ".cpp")))
DIGEST = hashlib.sha256(b"".join(path.read_bytes() for path in FILES)).hexdigest()[:16]
CFLAGS = ("-ffp-contract=off",)
if platform.machine() == "aarch64":
    CFLAGS += ("-march=armv8.2-a+fp16",)

amx_emulator = tvm_ffi.cpp.load(
    f"tilefoundry_amx_emulator_{DIGEST}",
    sources=[str(path) for path in FILES if path.suffix != ".h"],
    extra_cflags=CFLAGS,
    extra_include_paths=[str(HERE)],
    extra_ldflags=["-lm"],
)


def emulate(mnemonic, generation, operand, registers, memory):
    """Run an instruction, updating the 5120-byte register image and memory in place."""
    amx_emulator.emulate(
        mnemonic,
        generation,
        ctypes.c_int64(operand).value,
        utils.torch.frombuffer(registers, dtype=utils.torch.uint8),
        utils.torch.frombuffer(memory, dtype=utils.torch.uint8),
    )


def parse_writemask(value, group, mask_bits):
    return ctypes.c_uint64(amx_emulator.parse_writemask(value, group, mask_bits)).value


__all__ = ["emulate", "parse_writemask"]
