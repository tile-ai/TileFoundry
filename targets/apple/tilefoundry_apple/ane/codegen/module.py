"""Represent one ANE device translation unit and its C entry points."""

import json
import shutil
from collections.abc import Mapping
from importlib.resources import files

from tilefoundry import codegen, target, utils
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane import target as ane_target

from . import context, hwx, program, tir

PREAMBLE = '#include "tilefoundry/runtime/ane/launcher.h"'
LAUNCHER = "ane_launcher.cpp"
tvm_ffi = utils.LazyModule("tvm_ffi")


def entry_name(owner: core.Module, fn: core.PrimFunction) -> str:
    """The dotted name for the exported entry and its lifecycle registrations."""
    ref = next(
        ref for ref, reading in valuation.collect_functions(owner).items()
        if reading.function is fn
    )
    return f"{owner.name}.{ref.qualified_name}"


@codegen.register(ane_target.Target, codegen.Role.CALLEE, core.PrimFunction)
def called_as(
    fn: core.PrimFunction, symbol: str, unit_ids: tuple[codegen.UnitIdSignature, ...]
) -> codegen.CallableSignature:
    """Name the ANE entry and retain the logical input and output lists."""
    if unit_ids:
        raise ValueError(f"{fn.name}: ANE unit ids is not decoded yet")
    return codegen.CallableSignature(
        name=symbol,
        params=tuple(
            codegen.tensor_signature_of(param)
            for param in fn.params
            if not getattr(param, "is_const", False)
        ),
        output_count=fn.output_count,
    )


def function_image(
    fn: core.PrimFunction, constants: Mapping[str, bytes] | None = None
) -> hwx.Image:
    """Assemble an entry with supplied weights and biases, or zeros for its compiled skeleton.

    Each DMA base pair is flagged with the I/O segment of the buffer its task moves;
    the segments are ordered by external symbol name.
    """
    return assemble_image(fn, tir.build_context(fn, constants))


def assemble_image(fn: core.PrimFunction, ctx: context.Context) -> hwx.Image:
    io = tuple(
        hwx.TensorBinding(param.name, ctx.binding_desc(param))
        for param in fn.params
        if not getattr(param, "is_const", False)
    )
    outputs = fn.output_count
    if not 0 < outputs <= len(io):
        raise ValueError(f"{fn.name}: output count {outputs} does not fit {len(io)} parameters")
    split = len(io) - outputs
    if split > 4 or outputs > 3 or len(io) > 6:
        raise ValueError(f"{fn.name}: more than four inputs, three outputs or six I/O slots is not decoded yet")
    segments = hwx.segment_names(io)
    kernel_flags = dict.fromkeys(isa.COEFFICIENT_RELOCATIONS.keys() & isa.RELOCATION_SLOTS.keys(),
                                 isa.io_relocation(len(io)))
    flags = [kernel_flags | {register: isa.io_relocation(segments.index(tensor.name))
                            for register, tensor in moved.items()} for moved in ctx.transfers]
    stream = program.to_program(ctx.passes, flags, estimated_cycles=ctx.estimated_cycles,
                                live_out=ctx.live_out, kernel_reuse=ctx.kernel_reuse, l2_aliases=ctx.l2_aliases)
    relocs = tuple(
        hwx.Reloc(word, ctx.transfers[index][register].name)
        for word, (index, register, _) in hwx.base_slots(stream).items()
        if register not in isa.COEFFICIENT_RELOCATIONS
    )

    coefficients = []
    for (window, bias, _, _, _), layout in ctx.coefficients.items():
        coefficients.append(hwx.Coefficient(
            layout,
            ctx.constant_bytes(window, layout.lanes * layout.lane_bytes),
            b"" if bias is None else ctx.constant_bytes(bias, layout.lanes * layout.bias_bytes),
        ))
    consumers = {
        index: tuple(ctx.coefficients).index(key) for key, index in ctx.weight_uses
    }
    return hwx.Image(
        stream,
        io,
        relocs,
        output_count=outputs,
        coefficients=tuple(coefficients),
        coefficient_relocs=hwx.coefficient_relocations(stream, consumers),
    )


def byte_rows(image: bytes) -> str:
    """Render the bytes of one constant array."""
    return "\n".join(
        "  " + ", ".join(f"0x{byte:02x}" for byte in image[off : off + 16]) + ","
        for off in range(0, len(image), 16)
    )


def tensor_row(desc: isa.TensorDesc, host_shape: tuple[int, ...], binding_index: int) -> str:
    """Render one initializer compatible with the launcher header."""
    shape = ", ".join(map(str, desc.shape))
    strides = ", ".join(map(str, desc.strides))
    host = ", ".join(map(str, host_shape))
    return (
        f"  {{{json.dumps(desc.dtype)}, {{{shape}}}, {{{strides}}}, {desc.storage_bytes}, "
        f"{len(host_shape)}, {{{host}}}, {binding_index}}},"
    )


def emit_function(
    fn: core.PrimFunction, sig: codegen.CallableSignature, entry_name: str,
    *, image: hwx.Image | None = None,
) -> codegen.LinkableFunction:
    """Export a validated image and the range available for packed coefficients."""
    ctx = tir.build_context(fn) if image is None else None
    if ctx is not None:
        image = assemble_image(fn, ctx)
    blocks = []
    if ctx is not None:
        for (weight, bias, _, _, _), layout in ctx.coefficients.items():
            blocks.append((
                (layout.shape, layout.base, layout.lut.hex(), layout.bias, layout.depthwise, layout.palette_bits),
                (weight.constant.name, tuple(map(expr.static_dim_value, weight.constant.type.shape)), weight.offset),
                None if bias is None else (bias.constant.name, tuple(map(expr.static_dim_value, bias.constant.type.shape)), bias.offset),
            ))
    payload = image.to_bytes()
    symbol = sig.name
    offset, size = hwx.coefficient_range(payload) if blocks else (0, 0)
    if offset and any(payload[offset + size:]):
        raise ValueError("expected only zero padding after the final coefficient section")
    plan = json.dumps(json.dumps(blocks))
    params = ", ".join(f"DLTensor *arg_{index}" for index in range(len(sig.params)))
    declaration = f"void {symbol}(int64_t token, {params})"
    inputs = ", ".join(f"arg_{index}" for index in range(sig.input_count)) or "nullptr"
    outputs = ", ".join(f"arg_{index}" for index in range(sig.input_count, len(sig.params)))
    validation = "\n".join(
        f"  if (!ane_check_tensor(arg_{index}, {symbol}_io[{index}].host_shape, {symbol}_io[{index}].ndim, 16, false))\n"
        f'    TVM_FFI_THROW(ValueError) << "{entry_name}: {param.name} must be a CPU fp16 '
        f'tensor of shape {tuple(param.type.shape)} with nonnegative strides and bounded offsets";'
        for index, param in enumerate(sig.params)
    )
    inputs_by_name = sorted(item.name for item in image.io[:sig.input_count])
    outputs_by_name = sorted(item.name for item in image.io[sig.input_count:])
    indices = {name: index for group in (inputs_by_name, outputs_by_name) for index, name in enumerate(group)}
    rows = "\n".join(
        tensor_row(binding.desc, tuple(expr.static_dim_value(n) for n in param.type.shape), indices[binding.name])
        for binding, param in zip(image.io, sig.params)
    )
    definition = (
        f"static const uint8_t {symbol}_image[] = {{\n{byte_rows(payload)}\n}};\n"
        f"static const TensorDesc {symbol}_io[] = {{\n{rows}\n}};\n"
        f"static const AneEntry {symbol}_entry = {{\n"
        f"  {symbol}_image, sizeof({symbol}_image), {offset},\n"
        f"  {symbol}_io, {len(image.io) - image.output_count}, {image.output_count},\n"
        f"  {size}\n"
        f"}};\n{declaration} {{\n"
        f"{validation}\n"
        f"  DLTensor *inputs[] = {{{inputs}}};\n"
        f"  DLTensor *outputs[] = {{{outputs}}};\n"
        f"  ane_token_launch(token, inputs, {sig.input_count}, outputs, {sig.output_count});\n}}\n"
        f"TVM_FFI_STATIC_INIT_BLOCK() {{\n"
        f'  ane_register("{entry_name}", &{symbol}_entry,\n'
        f'    tvm::ffi::Function::FromTyped({symbol}, "{entry_name}"));\n'
        f'  tvm::ffi::Function::SetGlobal("{entry_name}.coefficient_plan",\n'
        f'    tvm::ffi::Function::FromTyped([]() {{ return tvm::ffi::String({plan}); }}), true);\n}}\n'
    )
    return codegen.LinkableFunction(fn.name, declaration + ";", definition)


@target.bind(ane_target.Target, codegen.LinkableModule)
class AneLinkableModule(codegen.LinkableModule):
    """The C++ translation unit for an ANE target group."""

    @classmethod
    def create(cls, tgt, owner, functions, ctx) -> "AneLinkableModule":
        """Emit all function images and launcher entry points in group order."""
        if ctx.codegen_context is not None and ctx.codegen_context.options.emit != "full":
            raise ValueError("ANE codegen requires full emission of lowered TIR")
        entries = []
        for fn in functions:
            if not isinstance(fn, core.PrimFunction) or fn.target != tgt:
                raise ValueError(f"{fn.name}: expected a lowered ANE function")
            sig = ctx.signature_of(fn)
            if sig.leading or sig.trailing:
                raise ValueError(f"{fn.name}: ANE launch geometry is not decoded yet")
            if ctx.codegen_context is not None:
                exported = ctx.codegen_context.symbols.by_function[id(fn)].export_name
            else:
                exported = entry_name(owner, fn)
            entries.append(emit_function(fn, sig, exported))
        if not entries:
            raise ValueError("ANE codegen requires at least one function")
        return cls(target="ane", language="cpp", preamble=PREAMBLE, functions=tuple(entries))

    def link(self, project: "CMakeProject") -> None:
        """Add the source, launcher headers, and Darwin link options."""
        if shutil.which("clang++") is None:
            raise RuntimeError("ANE link: 'clang++' not on PATH")
        super().link(project)
        project.include(files(__package__).joinpath("include"))
        if LAUNCHER not in project.sources:
            project.add_source(LAUNCHER, files(__package__).joinpath("launcher.cpp").read_text())
        project.append(
            'if(NOT APPLE OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")\n'
            '  message(FATAL_ERROR "ANE linking requires clang++ on macOS")\n'
            "endif()\n"
            'set_target_properties(${PROJECT_NAME} PROPERTIES SUFFIX ".so")\n'
            'target_link_libraries(${PROJECT_NAME} PRIVATE "-framework CoreFoundation"\n'
            '  "-framework IOSurface" "-framework Security" objc)\n'
            f"target_link_libraries(${{PROJECT_NAME}} PRIVATE {json.dumps(tvm_ffi.libinfo.find_libtvm_ffi())})\n"
        )


@target.bind(ane_target.Target, codegen.LinkedModule)
class AneLinkedModule(codegen.LinkedModule):
    """A linked ANE artifact produced by the shared CMake project."""

    @classmethod
    def create(cls, tgt, project, functions) -> "AneLinkedModule":
        """Let the shared project build the target contributions."""
        linked = project.build(functions)
        return cls(linked.library_path, linked.source, linked.functions)


__all__ = ["AneLinkableModule", "AneLinkedModule", "PREAMBLE", "emit_function", "entry_name", "function_image"]
