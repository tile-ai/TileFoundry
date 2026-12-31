"""Load compiled CUDA entries."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from tilefoundry import codegen, runtime, target, utils
from tilefoundry.ir import types
from tilefoundry_nvidia.cuda import target as cuda_target

tvm_ffi = utils.LazyModule("tvm_ffi")


@target.bind(cuda_target.Target, runtime.CompiledModule)
class CudaCompiledModule(runtime.CompiledModule):
    """A compiled entry whose kernels read the unit id of their card from constant memory.

    ``load_unit_ids`` is the function of the library that writes that id for every kernel, or
    None when no kernel of the program names ``gpu``.
    """

    def __init__(self, type: codegen.CallableSignature, fn: Callable, library_path: Path) -> None:
        super().__init__(type, fn, library_path)
        library = tvm_ffi.load_module(str(library_path))
        name = "tilefoundry_load_unit_ids"
        self.load_unit_ids = library.get_function(name) if library.implements_function(name) else None

    def load(self, resource: runtime.Resource, *, placement: "types.Placement | None" = None) -> None:
        """Write the unit id of *placement* to the current card, for every later call."""
        super().load(resource, placement=placement)
        if self.load_unit_ids is not None and placement is not None:
            self.load_unit_ids(int(placement.ids["gpu"]))

    def forward(self, *args):
        if self.load_unit_ids is not None and self.placement is None:
            raise ValueError(f"{self.type.name}: its kernels read the unit id of the card; pass placement= to load()")
        return super().forward(*args)


__all__ = ["CudaCompiledModule"]
