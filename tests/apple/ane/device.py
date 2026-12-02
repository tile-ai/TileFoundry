"""Run a compiled ANE module on this machine's neural engine.

The engine reads an image only from a cache directory that root owns, so a run
needs a ``sudo`` credential that is already valid; without one ``available`` is
false and a caller stops after code generation.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tilefoundry import codegen, runtime
from tilefoundry.ir import core
from tilefoundry_apple.ane import runtime as ane_runtime


@functools.cache
def available() -> bool:
    """Whether hardware runs were requested and the engine cache is writable via sudo."""
    if sys.platform != "darwin" or os.environ.get("TILEFOUNDRY_ANE_OFFLINE") != "0":
        return False
    return subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0


def emit(lowered: core.Module) -> str:
    """Generate the entry's translation unit, which produces and validates its image."""
    fn = lowered.entry_function()
    signature = codegen.signature.called_as(fn, codegen.mangle(lowered, fn), target=fn.target)
    ctx = codegen.EmitContext(codegen.registry, symbols={id(fn): signature}, target=fn.target)
    return fn.target.resolve(codegen.LinkableModule, lowered, (fn,), ctx).source


def strided(tensor):
    """The values of *tensor* in a view whose rows skip one element, so no axis is dense."""
    wide = tensor.new_zeros((*tensor.shape[:-1], tensor.shape[-1] + 1))
    wide[..., :-1] = tensor
    return wide[..., :-1]


def run(module, lowered: core.Module, inputs: tuple, *, image: bytes | None = None) -> tuple:
    """Load *module*, provisioning the image when asked, call it three times and close it.

    The inputs whose parameter is constant are the weights; the rest are call arguments.
    The trailing parameters are the outputs, which have no input. The first call allocates
    its output; the second passes strided arguments and output, which the launcher copies
    element by element; the third writes into a provided output. The calls reuse the
    instance's surfaces, so the first result must be unchanged after the last call.
    A pinned image is the single-evaluation device gate.
    """
    bound = tuple(zip(lowered.entry_function().params, inputs, strict=False))
    weights = {param.name: value for param, value in bound if param.is_const}
    arguments = [value for param, value in bound if not param.is_const]
    cached = None

    def provision(image, path):
        nonlocal cached
        cached = path
        with tempfile.TemporaryDirectory() as workdir:
            staged = Path(workdir) / "model.hwx"
            staged.write_bytes(image)
            subprocess.run(["sudo", "-n", "mkdir", "-p", str(cached.parent)], check=True)
            subprocess.run(["sudo", "-n", "cp", str(staged), str(cached)], check=True)

    try:
        if image is not None:
            module.load_image(image, provision=provision)
            return (module(*arguments),)
        try:
            module.load(runtime.DictResource(weights))
        except ane_runtime.ProvisionRequiredError as request:
            provision(request.image, request.path)
            module.load(runtime.DictResource(weights))
        first = module(*arguments)
        kept = first.clone()
        through = strided(first.new_empty(first.shape))
        module(*map(strided, arguments), through)
        provided = first.new_empty(first.shape)
        module(*arguments, provided)
        if not first.equal(kept):
            raise AssertionError("a later call changed the result of an earlier one")
        return first, through, provided
    finally:
        module.close()
        if cached is not None:
            subprocess.run(["sudo", "-n", "rm", "-rf", str(cached.parent)], check=True)
