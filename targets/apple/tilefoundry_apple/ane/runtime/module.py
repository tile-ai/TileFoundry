"""Build, load and close an ANE entry whose model one integer token owns."""

import tempfile
from dataclasses import replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Callable
from uuid import uuid4

from tilefoundry import codegen, runtime, target, utils
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, types
from tilefoundry_apple.ane import target as ane_target

tvm_ffi = utils.LazyModule("tvm_ffi")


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


def entry_name(owner: core.Module, fn: core.PrimFunction) -> str:
    """The dotted name *fn* and its lifecycle functions register under."""
    ref = next(
        ref for ref, reading in valuation.collect_functions(owner).items()
        if reading.function is fn
    )
    return f"{owner.name}.{ref.qualified_name}"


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
                    "create", "weights", "set_weight", "load", "cache_path", "image", "destroy"
                )
            }
        except ValueError as error:
            raise RuntimeError(
                f"ANE library {library_path} lacks registrations for entry {type.name!r}"
            ) from error
        self.weights = tuple(self.functions["weights"]())
        self._set_image = tvm_ffi.get_global_func(f"{type.name}.set_image", allow_missing=True)
        self._bind_surface = tvm_ffi.get_global_func(f"{type.name}.bind_surface", allow_missing=True)
        self._launch_bound = tvm_ffi.get_global_func(f"{type.name}.run_bound", allow_missing=True)
        self.program = 0
        self.closed = False

    @classmethod
    def create(cls, tgt, mod: core.Module, options) -> "AneCompiledModule | SparseModule":
        """Emit the lowered entry with the launcher, link it with clang++ and bind it."""
        fn = mod.entry_function()
        if not isinstance(fn, core.PrimFunction) or fn.target != tgt:
            raise ValueError(f"tilefoundry.build: Module.entry {mod.entry!r} is not a lowered ANE entry")
        signature = codegen.signature.called_as(fn, codegen.mangle(mod, fn), target=tgt)
        ctx = codegen.EmitContext(codegen.registry, symbols={id(fn): signature}, target=tgt)
        from tilefoundry_apple.ane.codegen.context import UnboundSparseWeightsError

        try:
            unit = tgt.resolve(codegen.LinkableModule, mod, (fn,), ctx)
        except UnboundSparseWeightsError:
            return SparseModule(fn, replace(signature, name=entry_name(mod, fn)))
        linked = codegen.link_modules(
            (unit,),
            workdir=tempfile.mkdtemp(prefix=f"tilefoundry_build_{mod.entry}_"),
            lib_name=mod.name,
            functions=(),
            host=tgt,
            host_cxx="clang++",
        )
        return cls.from_library(linked.library_path, replace(signature, name=entry_name(mod, fn)))

    @classmethod
    def link_image(cls, fn: core.PrimFunction, image, signature=None):
        """Link a compiler-validated fixed image with the normal ANE launcher."""
        from tilefoundry_apple.ane.codegen.module import PREAMBLE, AneLinkableModule, emit_function

        symbol = f"ane_bound_{uuid4().hex}"
        if signature is None:
            from tilefoundry.ir import expr

            params = tuple(
                codegen.TensorSignature(binding.name, types.TensorType(
                    binding.desc.shape, expr.DType.f16, None, expr.StorageKind.GMEM,
                ))
                for binding in image.io
            )
            signature = codegen.CallableSignature(symbol, params, output_count=image.output_count)
        else:
            signature = replace(signature, name=symbol)
        unit = AneLinkableModule(
            target="ane", language="cpp", preamble=PREAMBLE,
            functions=(emit_function(fn, signature, symbol, image=image),),
        )
        linked = codegen.link_modules(
            (unit,), workdir=tempfile.mkdtemp(prefix="tilefoundry_bound_"), lib_name=symbol,
            functions=(), host=fn.target, host_cxx="clang++",
        )
        return cls.from_library(linked.library_path, signature)

    def load(
        self, resource: runtime.Resource, *, placement: "types.Placement | None" = None
    ) -> None:
        """Write the weights into a new instance and bind it once its model loads."""
        if placement is not None:
            raise ValueError(f"{self.name}: ANE placement is not decoded yet")

        def fill(candidate):
            for name in self.weights:
                try:
                    tensor = resource.load(name)
                except KeyError as error:
                    raise KeyError(f"{self.name}: missing weight {name!r}") from error
                if (
                    not isinstance(tensor, utils.torch.Tensor)
                    or tensor.device.type != "cpu"
                    or tensor.dtype != utils.torch.float16
                ):
                    raise ValueError(f"{self.name}: weight {name} must be a CPU fp16 tensor")
                self.functions["set_weight"](candidate, name, tensor.contiguous())

        self._load(fill)

    def load_image(self, image: bytes, *, provision: Callable[[bytes, Path], None] | None = None) -> None:
        """Load a validated image of this compiled entry with its coefficients already packed."""
        def fill(candidate):
            if bytes(self.functions["image"](candidate)) == image:
                return
            if self._set_image is None:
                raise RuntimeError(f"{self.name}: ANE library does not support packed images")
            self._set_image(self.functions["create"], candidate, image)
            if bytes(self.functions["image"](candidate)) != image:
                raise ValueError(f"{self.name}: packed image differs from the native token")

        self._load(fill, provision=provision)

    def _load(self, fill, *, provision=None) -> None:
        if self.closed:
            raise RuntimeError(f"{self.name}: ANE module is closed")
        self.fn = partial(unavailable, "must be loaded before forward")
        previous, self.program = self.program, 0
        self.functions["destroy"](previous)
        candidate = self.functions["create"]()
        try:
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
        if self._bind_surface is None:
            raise RuntimeError(f"{self.name}: ANE library does not support external surfaces")
        if not isinstance(surface_id, int) or isinstance(surface_id, bool) or not 0 < surface_id < 2**32:
            raise ValueError(f"{self.name}: invalid IOSurface ID {surface_id!r}")
        for slot, param in enumerate(self.type.params):
            if param.name == name:
                self._bind_surface(self.functions["create"], self.program, slot, surface_id)
                return
        raise ValueError(f"{self.name}: no I/O named {name!r}")

    def run_bound(self, *, allow_io_alias: bool = False) -> None:
        """Synchronously evaluate over the bound IOSurfaces without host transfers."""
        if not self.program or self.closed:
            raise RuntimeError(f"{self.name}: ANE module must be loaded before run_bound")
        if self._launch_bound is None:
            raise RuntimeError(f"{self.name}: ANE library does not support external surfaces")
        if not isinstance(allow_io_alias, bool):
            raise TypeError("allow_io_alias must be a bool")
        self._launch_bound(self.functions["create"], self.program, allow_io_alias)

    def close(self) -> None:
        """Unbind the entry and release the instance; repeated calls are safe."""
        self.fn = partial(unavailable, "is closed")
        self.closed = True
        previous, self.program = self.program, 0
        self.functions["destroy"](previous)


class SparseModule(runtime.CompiledModule):
    """Bind an ANE entry whose aligned coefficient lane sizes depend on its weights."""

    def __init__(self, fn, signature):
        super().__init__(signature, partial(unavailable, "must be loaded before forward"), None)
        self.entry_function = fn
        self.weight_types = {param.name: param.type for param in fn.params if getattr(param, "is_const", False)}
        self.weights = tuple(self.weight_types)
        self.native = None
        self.payload = None
        self.closed = False

    def prepare(self, resource) -> tuple[AneCompiledModule, bytes]:
        """Link the weight-dependent image without touching the device."""
        if self.closed:
            raise RuntimeError(f"{self.name}: ANE module is closed")
        constants = {}
        for name in self.weights:
            tensor = resource.load(name)
            if (not isinstance(tensor, utils.torch.Tensor) or tensor.device.type != "cpu"
                    or tensor.dtype != utils.torch.float16 or tuple(tensor.shape) != self.weight_types[name].shape):
                raise ValueError(f"{self.name}: weight {name} must be a CPU fp16 tensor "
                                 f"of shape {self.weight_types[name].shape}")
            constants[name] = tensor.contiguous().numpy().tobytes()

        from tilefoundry_apple.ane.codegen.module import function_image

        image = function_image(self.entry_function, constants)
        payload = image.to_bytes()
        if payload != self.payload:
            native = AneCompiledModule.link_image(self.entry_function, image, self.type)
            if self.native is not None:
                self.native.close()
            self.native, self.payload = native, payload
            self.library_path = native.library_path
        return self.native, payload

    def load(self, resource, *, placement=None):
        if placement is not None:
            raise ValueError(f"{self.name}: ANE placement is not decoded yet")
        native, payload = self.prepare(resource)
        self.fn = partial(unavailable, "must be loaded before forward")
        native.load_image(payload)
        self.fn = native.fn

    def close(self):
        self.fn = partial(unavailable, "is closed")
        self.closed = True
        if self.native is not None:
            self.native.close()


__all__ = ["AneCompiledModule", "ProvisionRequiredError", "Status", "entry_name"]
