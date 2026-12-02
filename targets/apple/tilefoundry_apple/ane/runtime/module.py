"""Build, load and close an ANE entry whose model one integer token owns."""

import tempfile
from dataclasses import replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Callable

from tilefoundry import codegen, runtime, target, utils
from tilefoundry.ir import core, types
from tilefoundry_apple.ane import abi
from tilefoundry_apple.ane import target as ane_target

tvm_ffi = utils.LazyModule("tvm_ffi")
entry_name = abi.entry_name


class Status(IntEnum):
    """AneStatus values from codegen/include/tilefoundry/runtime/ane/launcher.h."""

    OK = 0
    UNAVAILABLE = 1
    NOT_PROVISIONED = 2
    LOAD_FAILED = 3
    BAD_ARGUMENT = 4
    EVALUATE_FAILED = 5
    UNLOAD_FAILED = 6


class ProvisionRequiredError(RuntimeError):
    """An assembled image and the cache file the caller must provision."""

    def __init__(self, image: bytes, path: Path) -> None:
        super().__init__(f"ANE image must be provisioned at {path}")
        self.image = image
        self.path = path


def unavailable(reason: str, *args) -> None:
    """Refuse a call without a loaded instance using the inherited entry ABI."""
    raise RuntimeError(f"ANE module {reason}")


def check(status: int, operation: str) -> None:
    """Turn a native failure into an operation-specific Python error."""
    if status != Status.OK:
        raise RuntimeError(f"{operation} returned ANE status {status}")


@target.bind(ane_target.Target, runtime.CompiledModule)
class AneCompiledModule(runtime.CompiledModule):
    """A compiled entry whose FFI callable binds one library-owned instance token."""

    def __init__(
        self, type: codegen.CallableSignature, fn: Callable, library_path: Path
    ) -> None:
        super().__init__(type, partial(unavailable, "must be loaded before forward"), library_path)
        self.entry_fn = fn
        try:
            self.functions = {
                name: tvm_ffi.get_global_func(f"{type.name}.{name}")
                for name in (
                    "create", "load", "cache_path", "image", "destroy",
                    "weight_names", "set_weight", "pack_weights", "set_image",
                )
            }
        except ValueError as error:
            raise RuntimeError(
                f"ANE library {library_path} lacks registrations for entry {type.name!r}"
            ) from error
        self.weight_names = tuple(map(str, self.functions["weight_names"]()))
        self.bind_surface = tvm_ffi.get_global_func(f"{type.name}.bind_surface", allow_missing=True)
        self.launch_bound = tvm_ffi.get_global_func(f"{type.name}.run_bound", allow_missing=True)
        self.program = 0
        self.closed = False

    @classmethod
    def create(cls, tgt, mod: core.Module, options) -> "AneCompiledModule":
        """Emit the lowered entry with the launcher, link it with clang++ and bind it."""
        fn = mod.entry_function()
        if not isinstance(fn, core.PrimFunction) or fn.target != tgt:
            raise ValueError(f"tilefoundry.build: Module.entry {mod.entry!r} is not a lowered ANE entry")
        signature = codegen.signature.called_as(fn, codegen.mangle(mod, fn), target=tgt)
        ctx = codegen.EmitContext(codegen.registry, symbols={id(fn): signature}, target=tgt)

        unit = tgt.resolve(codegen.LinkableModule, mod, (fn,), ctx)
        linked = codegen.link_modules(
            (unit,),
            workdir=tempfile.mkdtemp(prefix=f"tilefoundry_build_{mod.entry}_"),
            lib_name=mod.name,
            functions=(),
            host=tgt,
            host_cxx="clang++",
        )
        return cls.from_library(linked.library_path, replace(signature, name=entry_name(mod, fn)))

    def load(
        self, resource: runtime.Resource, *, placement: "types.Placement | None" = None
    ) -> None:
        """Pack constants for this entry and load an independent instance."""
        if placement is not None:
            raise ValueError(f"{self.name}: ANE placement is not decoded yet")
        self.load_instance(partial(self.pack_coefficients, resource=resource))

    def pack_coefficients(self, candidate: int, resource: runtime.Resource) -> None:
        """Pass logical resource tensors to the compiled entry's SDK."""
        for index, name in enumerate(self.weight_names):
            tensor = resource.load(name)
            if not isinstance(tensor, utils.torch.Tensor):
                raise ValueError(f"ANE weight {name} must be a CPU fp16 tensor")
            self.functions["set_weight"](candidate, index, tensor.detach().contiguous())
        if self.weight_names:
            self.functions["pack_weights"](candidate)

    def packed_image(self, resource: runtime.Resource) -> bytes:
        """Pack an image for provisioning or caching without loading a device."""
        if self.closed:
            raise RuntimeError(f"{self.name}: ANE module is closed")
        candidate = self.functions["create"]()
        try:
            self.pack_coefficients(candidate, resource)
            return bytes(self.functions["image"](candidate))
        finally:
            self.functions["destroy"](candidate)

    def load_image(self, image: bytes, *, provision: Callable[[bytes, Path], None] | None = None) -> None:
        """Load a validated image of this compiled entry with its coefficients already packed."""
        def fill(candidate):
            self.functions["set_image"](self.functions["create"], candidate, image)

        self.load_instance(fill, provision=provision)

    def load_instance(self, fill=None, *, provision=None) -> None:
        """Replace the active native instance and optionally provision its image."""
        if self.closed:
            raise RuntimeError(f"{self.name}: ANE module is closed")
        self.fn = partial(unavailable, "must be loaded before forward")
        previous, self.program = self.program, 0
        self.functions["destroy"](previous)
        candidate = self.functions["create"]()
        try:
            if fill is not None:
                fill(candidate)
            status = self.functions["load"](candidate)
            if status == Status.NOT_PROVISIONED:
                image = bytes(self.functions["image"](candidate))
                path = Path(self.functions["cache_path"](candidate))
                if provision is None:
                    raise ProvisionRequiredError(image, path)
                provision(image, path)
                status = self.functions["load"](candidate)
            check(status, "ane_load")
        except BaseException:
            self.functions["destroy"](candidate)
            raise
        self.program = candidate
        self.fn = partial(self.entry_fn, candidate)

    def bind(self, name: str, surface_id: int) -> None:
        """Retain an external IOSurface with the physical layout of the named I/O."""
        if not self.program or self.closed:
            raise RuntimeError(f"{self.name}: ANE module must be loaded before bind")
        if self.bind_surface is None:
            raise RuntimeError(f"{self.name}: ANE library does not support external surfaces")
        if not isinstance(surface_id, int) or isinstance(surface_id, bool) or not 0 < surface_id < 2**32:
            raise ValueError(f"{self.name}: invalid IOSurface ID {surface_id!r}")
        for slot, param in enumerate(self.type.params):
            if param.name == name:
                self.bind_surface(self.functions["create"], self.program, slot, surface_id)
                return
        raise ValueError(f"{self.name}: no I/O named {name!r}")

    def run_bound(self, *, allow_io_alias: bool = False) -> None:
        """Synchronously evaluate over the bound IOSurfaces without host transfers."""
        if not self.program or self.closed:
            raise RuntimeError(f"{self.name}: ANE module must be loaded before run_bound")
        if self.launch_bound is None:
            raise RuntimeError(f"{self.name}: ANE library does not support external surfaces")
        if not isinstance(allow_io_alias, bool):
            raise TypeError("allow_io_alias must be a bool")
        self.launch_bound(self.functions["create"], self.program, allow_io_alias)

    def close(self) -> None:
        """Unbind the entry and release the instance; repeated calls are safe."""
        self.fn = partial(unavailable, "is closed")
        self.closed = True
        previous, self.program = self.program, 0
        self.functions["destroy"](previous)


__all__ = ["AneCompiledModule", "ProvisionRequiredError", "Status", "entry_name"]
